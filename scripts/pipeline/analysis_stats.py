"""Statistical tests and supplemental decoding analyses."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from config import SEED

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except Exception:  # pragma: no cover - dependency check happens at runtime
    LogisticRegression = None


def bootci(x: np.ndarray, n: int = 5000, seed: int = SEED) -> tuple[float, float]:
    """Bootstrap a 95% confidence interval for the mean."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = [np.mean(rng.choice(x, size=len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
def paired_test(df: pd.DataFrame, value: str, state_b: str = "PreLate", label: str = "") -> dict:
    """Compare NW against another state using recording-level paired means of certain value.

    Each recording contributes one paired difference:
    mean(state_b) - mean(NW). The Wilcoxon signed-rank p-value is the primary
    nonparametric test of whether the differences are greater than zero. The
    bootstrap CI, Cohen's dz, and direction consistency are supporting summaries:
    they describe effect size, uncertainty, and how many recordings show the
    expected direction rather than acting as separate primary tests.

    Returned fields:
    - label: readable analysis name, so combined statistics tables remain clear.
    - n: number of recordings with both NW and state_b; this is the effective
      paired sample size for the test.
    - mean_diff: mean recording-level difference, mean(state_b) - mean(NW);
      this gives the raw effect magnitude in the units of ``value``.
    - ci_low/ci_high: bootstrap 95% CI for mean_diff; this describes precision
      and uncertainty around the estimated effect, not just significance.
    - cohens_dz: paired-effect size, mean(diff) / SD(diff); this tells how
      large the paired effect is after standardizing by between-recording
      variability, not just whether it is statistically significant.
    - wilcoxon_p: one-sided Wilcoxon signed-rank p-value for diff > 0; this is
      the primary nonparametric evidence that the paired differences are
      consistently positive.
    - direction_positive/direction_total: count of recordings with diff > 0;
      this shows whether the effect is broadly shared across recordings or
      driven by only a few large recordings.
    - direction_consistency: compact text form, e.g. "10/12", for readable
      reporting of the same direction-count information.
    """
    vals = []
    for rec, rec_df in df.groupby("recording_id"):
        states = set(rec_df["state"])
        if "NW" not in states or state_b not in states:
            continue
        nw = rec_df.loc[rec_df["state"] == "NW", value].mean()
        state_val = rec_df.loc[rec_df["state"] == state_b, value].mean()
        if np.isfinite(nw) and np.isfinite(state_val):
            vals.append({"recording_id": rec, "NW": nw, state_b: state_val, "diff": state_val - nw})
    paired_df = pd.DataFrame(vals)
    diffs = paired_df["diff"].to_numpy(float) if not paired_df.empty else np.array([])
    if len(diffs) == 0:
        return {
            "label": label,
            "n": 0,
            "mean_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "cohens_dz": np.nan,
            "wilcoxon_p": np.nan,
            "direction_positive": 0,
            "direction_total": 0,
            "direction_consistency": "0/0",
        }
    try: # Runs a one-sided Wilcoxon signed-rank test
        p_val = float(wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
    except Exception:
        p_val = np.nan
    ci_low, ci_high = bootci(diffs)
    dz = float(np.mean(diffs) / (np.std(diffs, ddof=1) + 1e-12)) if len(diffs) > 1 else np.nan
    direction_positive = int(np.sum(diffs > 0))
    direction_total = int(len(diffs))
    return {
        "label": label,
        "n": direction_total,
        "mean_diff": float(np.mean(diffs)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "cohens_dz": dz,
        "wilcoxon_p": p_val,
        "direction_positive": direction_positive,
        "direction_total": direction_total,
        "direction_consistency": f"{direction_positive}/{direction_total}",
    }

def adjust(df: pd.DataFrame) -> pd.DataFrame:
    """Add FDR and Holm adjusted p-values for a statistics table.

    This original pipeline helper always adjusts the ``wilcoxon_p`` column.
    Therefore, the output columns ``fdr_p`` and ``holm_p`` are adjusted Wilcoxon
    p-values. Unlike validation v2, this table does not include separate
    sign-test or sign-flip p-values.

    The adjustment depends on how many tests are in the table.
    """
    df = df.copy()
    p = df["wilcoxon_p"].to_numpy(float)
    mask = np.isfinite(p)
    df["fdr_p"] = np.nan
    df["holm_p"] = np.nan
    if mask.sum():
        df.loc[mask, "fdr_p"] = multipletests(p[mask], method="fdr_bh")[1]
        df.loc[mask, "holm_p"] = multipletests(p[mask], method="holm")[1]
    return df

def decoding(power: pd.DataFrame, seed: int, n_perm: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ Run leave-one-recording-out EEG power decoding and fixed-score nulls.
    This function tests whether EEG spectral power features can classify brain state. """
    if LogisticRegression is None: # If scikit-learn is not installed, it skips decoding.
        return pd.DataFrame(), pd.DataFrame()
    feature_cols = [c for c in power.columns if c.startswith("bandpower_")] # Finds all channel-level bandpower columns
    rows = []
    null_rows = []
    rng = np.random.default_rng(seed)

    # two classification tasks: PreLate vs NW and FoG vs NW
    for task_name, positive, negative in [
        ("PreLate_vs_NW", "PreLate", "NW"),
        ("FoG_vs_NW", "FoG", "NW"),
    ]:
        # For each classification task: keeps only epochs from the two states being classified.
        df = power[power["state"].isin([negative, positive])].copy().dropna(subset=feature_cols)
        if df.empty:
            continue
        x = df[feature_cols].to_numpy(float)
        y = (df["state"] == positive).astype(int).to_numpy() # creates binary labels
        groups = df["recording_id"].to_numpy() # stores recording IDs for leave-one-group-out validation.
        scores = np.full(len(y), np.nan)
        for train_idx, test_idx in LeaveOneGroupOut().split(x, y, groups):
            # 1. Train on all recordings except one. 2. Test on the held-out recording. 3. Repeat until every recording has been held out once.
            if len(np.unique(y[train_idx])) < 2: # skips training if the training data only has one class.
                continue
            pipe = Pipeline( # builds a model pipeline: 1. Standardize each feature; 2. Fit logistic regression classifier
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            solver="liblinear",
                            random_state=seed,
                        ),
                    ),
                ]
            )
            pipe.fit(x[train_idx], y[train_idx])  # fits the model on the training data
            scores[test_idx] = pipe.predict_proba(x[test_idx])[:, 1] # stores predicted probability for the held-out recording.
        mask = np.isfinite(scores) # keeps epochs that actually received predictions.
        y0 = y[mask] # real labels
        sc = scores[mask] # predicted probabilities
        pred = (sc >= 0.5).astype(int) # converts probabilities into class predictions: >= 0.5 -> positive class; < 0.5 -> negative class
        if len(np.unique(y0)) < 2:
            continue
        ba = float(balanced_accuracy_score(y0, pred)) # Balanced accuracy
        auc = float(roc_auc_score(y0, sc)) # AUROC. This measures how well the probability scores separate the two states
        ba_null = []
        auc_null = []
        for _ in range(n_perm): # randomly shuffles the true labels so the labels no longer match the real epochs to produce chance-level performance
            yp = rng.permutation(y0)
            ba_null.append(balanced_accuracy_score(yp, pred))
            auc_null.append(roc_auc_score(yp, sc))
        ba_null = np.asarray(ba_null, dtype=float)
        auc_null = np.asarray(auc_null, dtype=float)
        # estimates p-values by comparing observed performance to shuffled-label null distributions.
        rows.append(
            {
                "task": task_name,
                "balanced_accuracy": ba,
                "auroc": auc,
                "p_balanced_accuracy": float((np.sum(ba_null >= ba) + 1) / (n_perm + 1)), # calculates the permutation p-value
                "p_auroc": float((np.sum(auc_null >= auc) + 1) / (n_perm + 1)), # calculates the permutation p-value
                "n_epochs": int(len(y0)),
                "n_recordings": int(len(np.unique(groups[mask]))),
                "n_features": int(len(feature_cols)),
                "epoch_sampling": "all_available",
            }
        )
        for i, val in enumerate(ba_null):
            null_rows.append(
                {
                    "task": task_name,
                    "metric": "balanced_accuracy",
                    "iteration": i,
                    "value": float(val),
                    "observed": ba,
                }
            )
        for i, val in enumerate(auc_null):
            null_rows.append(
                {
                    "task": task_name,
                    "metric": "auroc",
                    "iteration": i,
                    "value": float(val),
                    "observed": auc,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(null_rows)
