"""Statistical helpers for PFCI v2 validation."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.multitest import multipletests

from .config import SEED


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"

def bootstrap_ci(x: np.ndarray, func=np.mean, n_boot: int = 5000, seed: int = SEED) -> tuple[float, float]:
    """Bootstrap a 95% CI for a supplied summary function, e.g. mean or median."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = [func(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def signflip_p(diffs: np.ndarray) -> float:
    """One-sided sign-flip permutation p-value for mean paired difference > 0.

    This is added in validation v2 as a distribution-light robustness check.
    The original pipeline paired_test reports Wilcoxon only; v2 reports
    Wilcoxon, sign test, and sign-flip evidence side by side.
    """
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        return np.nan
    observed = float(np.mean(diffs))
    if len(diffs) <= 20:
        # Exhaustive enumeration is feasible for the current recording counts.
        vals = []
        for signs in product([-1, 1], repeat=len(diffs)):
            vals.append(float(np.mean(diffs * np.asarray(signs))))
        vals = np.asarray(vals)
        return float(np.mean(vals >= observed - 1e-15))
    # For larger datasets, approximate the same sign-flip null by Monte Carlo.
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(20000):
        signs = rng.choice([-1, 1], size=len(diffs), replace=True)
        vals.append(float(np.mean(diffs * signs)))
    vals = np.asarray(vals)
    return float((np.sum(vals >= observed) + 1) / (len(vals) + 1))

def capdf(df: pd.DataFrame, states: list[str], cap: int | None = 10) -> pd.DataFrame:
    parts = []
    for _, rec_df in df[df["state"].isin(states)].groupby("recording_id"):
        for _, state_df in rec_df.groupby("state"):
            sort_cols = [c for c in ["task_id", "start", "epoch_id"] if c in state_df.columns]
            state_df = state_df.sort_values(sort_cols)
            if cap is not None and len(state_df) > cap:
                offset = (len(state_df) - cap) // 2
                state_df = state_df.iloc[offset : offset + cap]
            state_df = state_df.copy()
            state_df.attrs = {}
            parts.append(state_df)
    if not parts:
        return df.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)

def keep_recordings_with_state_counts(df: pd.DataFrame, required: dict[str, int]) -> pd.DataFrame:
    """Keep recordings with enough epochs in each required state."""
    counts = df.groupby(["recording_id", "state"]).size().unstack(fill_value=0)
    keep_mask = pd.Series(True, index=counts.index)
    for state, min_count in required.items():
        state_counts = counts[state] if state in counts.columns else pd.Series(0, index=counts.index)
        keep_mask &= state_counts >= min_count
    keep = counts.index[keep_mask]
    out = df[df["recording_id"].isin(keep)].copy()
    out.attrs = {}
    return out

def recording_diffs(df: pd.DataFrame, state: str, value: str = "PFCI_v2") -> pd.DataFrame:
    """Return one paired NW-vs-state difference per recording.

    Both the original pipeline and validation v2 use recording-level paired
    means, not epoch-level tests. Each eligible recording contributes one value:
    mean(state) - mean(NW). Recordings missing either state are excluded here.
    """
    # Average epochs within each recording/state, then reshape to one row per recording.
    wide = df.groupby(["recording_id", "state"])[value].mean().unstack()
    if "NW" not in wide.columns or state not in wide.columns:
        return pd.DataFrame(columns=["recording_id", "NW", state, "diff"])
    wide = wide.dropna(subset=["NW", state]).copy()
    wide["diff"] = wide[state] - wide["NW"]
    return wide[["NW", state, "diff"]].reset_index()

def paired_stats(df: pd.DataFrame, state: str, label: str, value: str = "PFCI_v2", family: str = "") -> dict:
    """Compare NW against another state using recording-level paired means.

    This is the validation-v2 counterpart of pipeline.analysis_stats.paired_test.
    Shared behavior:
    - one paired difference per recording: mean(state) - mean(NW)
    - one-sided Wilcoxon signed-rank test for differences > 0
    - bootstrap CI for the mean difference
    - Cohen's dz and direction consistency

    v2 additions:
    - records the compared state and validation family
    - reports median_diff and a bootstrap CI for the median
    - adds a one-sided binomial sign test
    - adds a one-sided sign-flip permutation p-value
    """
    rec = recording_diffs(df, state, value)
    diffs = rec["diff"].to_numpy(float) if not rec.empty else np.asarray([])
    if len(diffs) == 0:
        return {
            "label": label,
            "state": state,
            "family": family,
            "n": 0,
            "mean_diff": np.nan,
            "median_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "median_ci_low": np.nan,
            "median_ci_high": np.nan,
            "cohens_dz": np.nan,
            "wilcoxon_p": np.nan,
            "sign_p": np.nan,
            "signflip_p": np.nan,
            "direction_positive": 0,
            "direction_total": 0,
            "direction_consistency": "0/0",
        }

    # Mean and median intervals provide complementary summaries: the original
    # pipeline reports only the mean CI, while v2 also reports median robustness.
    ci_low, ci_high = bootstrap_ci(diffs, np.mean)
    med_ci_low, med_ci_high = bootstrap_ci(diffs, np.median)
    pos = int(np.sum(diffs > 0))
    total = int(len(diffs))
    try:
        wilcox = float(wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
    except Exception:
        wilcox = np.nan
    return {
        "label": label,
        "state": state,
        "family": family,
        "n": total,
        "mean_diff": float(np.mean(diffs)),
        "median_diff": float(np.median(diffs)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "median_ci_low": med_ci_low,
        "median_ci_high": med_ci_high,
        "cohens_dz": float(np.mean(diffs) / (np.std(diffs, ddof=1) + 1e-12)) if total > 1 else np.nan,
        "wilcoxon_p": wilcox,
        # Sign-based tests ask whether positive directions are more common than
        # chance, reducing reliance on effect-size magnitude.
        "sign_p": float(binomtest(pos, total, 0.5, alternative="greater").pvalue),
        "signflip_p": signflip_p(diffs),
        "direction_positive": pos,
        "direction_total": total,
        "direction_consistency": f"{pos}/{total}",
    }

def adjust_family(df: pd.DataFrame, p_col: str = "wilcoxon_p") -> pd.DataFrame:
    """Add FDR and Holm p-values within each validation family.

    By default, this function adjusts ``wilcoxon_p`` only, because
    ``p_col="wilcoxon_p"``. Therefore, the output columns ``fdr_p`` and
    ``holm_p`` are adjusted Wilcoxon p-values. The v2 table may also contain
    ``sign_p`` and ``signflip_p``, but those are not adjusted unless this
    function is explicitly called with ``p_col="sign_p"`` or
    ``p_col="signflip_p"``.

    A "family" is a related group of tests that answer the same kind of
    question. For example, cap-sensitivity rows use ``family="sampling"``, while
    artifact-control rows use ``family="artifact"``. Multiple-comparison
    correction is then applied within each group. Example:

    sampling: Cap 5, Cap 10, Cap 20, All epochs
    artifact: Remove high EMG, Remove high ACC/Gyro, Residualized artifacts
    components: five PFCI components
    state_specificity: PreEarly, PreWide, PreLate, PreControl, FoG, Post

    If a table contains Cap 5, Cap 10, Cap 20, and All epochs, all with
    ``family="sampling"``, their p-values are corrected together. If the same
    table also contains Remove high EMG and Remove high ACC/Gyro rows with
    ``family="artifact"``, those artifact p-values are corrected separately.

    Difference from the original pipeline adjust(): pipeline adjustment treats
    every row in the supplied table as one correction family. Validation v2 uses
    the explicit ``family`` column, so sampling checks are adjusted with sampling
    checks, artifact checks with artifact checks, component checks with component
    checks, and so on. In practice, the two approaches give the same corrected
    values since each pipeline output table currently corresponds to just one family;
    They would only differ if multiple families are pooled into one table
    or if all tests are corrected globally as a single family.
    """
    df = df.copy()
    df["fdr_p"] = np.nan
    df["holm_p"] = np.nan
    for family, idx in df.groupby("family").groups.items():
        # Apply multiple-comparison correction only to finite p-values in this family.
        p = df.loc[idx, p_col].to_numpy(float)
        mask = np.isfinite(p)
        if mask.any():
            idx_arr = np.asarray(list(idx))
            df.loc[idx_arr[mask], "fdr_p"] = multipletests(p[mask], method="fdr_bh")[1]
            df.loc[idx_arr[mask], "holm_p"] = multipletests(p[mask], method="holm")[1]
    return df

def support_score(p: float) -> float:
    # converter: smaller p-value => larger support_score
    if not np.isfinite(p):
        return np.nan
    return float(-np.log10(max(p, np.nextafter(0, 1))))

def make_validation_matrix(
    primary: pd.DataFrame,
    window: pd.DataFrame,
    sampling: pd.DataFrame,
    artifact: pd.DataFrame,
    channel: pd.DataFrame,
) -> pd.DataFrame:
    """Combine key validation statistics into one summary table."""
    rows = []

    # Select the main validation checks that summarize the evidence for PFCI v2.
    selected = [
        ("Primary late pre-FoG", primary.iloc[0], "Primary"),
        ("Onset-contamination control", window.loc[window["state"] == "PreControl"].iloc[0], "Temporal specificity"),
        ("Early pre-FoG negative control", window.loc[window["state"] == "PreEarly"].iloc[0], "Temporal specificity"),
        ("Channel-pair validation", channel.iloc[0], "Connectivity validation"),
    ]

    # Add one row for each named core validation check.
    # Take each selected validation result, add a readable validation label and category, then store it as one row in the summary table.
    for label, row, category in selected:
        item = row.to_dict()
        item["validation_label"] = label
        item["category"] = category
        rows.append(item)

    # Add rows for epoch-count robustness checks.
    for _, row in sampling.iterrows():
        item = row.to_dict()
        item["validation_label"] = f"Sampling: {row['label']}"
        item["category"] = "Sampling robustness"
        rows.append(item)

    # Add rows for artifact-control checks.
    for _, row in artifact.iterrows():
        item = row.to_dict()
        item["validation_label"] = row["label"]
        item["category"] = "Artifact control"
        rows.append(item)

    # Convert FDR-adjusted p-values into a compact support score for reporting.
    mat = pd.DataFrame(rows)
    mat["support_score"] = mat["fdr_p"].apply(support_score)
    return mat
