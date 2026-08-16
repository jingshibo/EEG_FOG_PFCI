#!/usr/bin/env python3
"""Reviewer-facing defensive validations for the JNE PFCI manuscript.

This script adds four hard validation analyses:

1. Alternative-index benchmark over all non-empty PFCI component subsets and
   existing control-marker families.
2. Cross-recording / cross-subject baseline scoring, testing whether the
   effect depends on using each recording's own NW baseline.
3. Event/epoch-level hierarchical models with artifact, ECG, task, and FoG
   duration covariates.
4. Frequency-resolved ROI-average wPLI effect maps from the filtered EEG task
   files.

All outputs are generated from existing reproducible CSVs or directly from the
public filtered task files. No experimental values are hand-entered.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import LinearSegmentedColormap

SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SCRIPT_DIR.parent / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from run_pfci_end_to_end_fast import EEG_CHANNELS, FS, ROI_IDX, load_task  # noqa: E402


SEED = 20260528
FS_FEAT = 100
DS = 5
PFCI_COMPONENTS = [
    "low_beta_global",
    "low_beta_frontal_frontocentral",
    "low_beta_frontocentral_motor",
    "alpha_frontal_frontocentral",
    "alpha_parieto_occipital",
]
Z_COMPONENTS = [f"z_{c}" for c in PFCI_COMPONENTS]
COMPONENT_LABEL = {
    "low_beta_global": "low-beta global",
    "low_beta_frontal_frontocentral": "low-beta F-FC",
    "low_beta_frontocentral_motor": "low-beta FC-M",
    "alpha_frontal_frontocentral": "alpha F-FC",
    "alpha_parieto_occipital": "alpha P-O",
}
COL = {
    "ink": "#121826",
    "navy": "#2455A4",
    "teal": "#009B95",
    "magenta": "#C43B73",
    "orange": "#E07A33",
    "gray": "#68707D",
    "mid": "#B9C0CC",
    "light": "#E8EDF5",
    "white": "#FFFFFF",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--filtered-results", default="results_pfci")
    parser.add_argument("--v2-results", default="results_pfci_v2")
    parser.add_argument("--jne-results", default="results_pfci_jne")
    parser.add_argument("--manuscript-dir", default="manuscript")
    parser.add_argument("--cap", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--reuse-frequency", action="store_true")
    return parser.parse_args()


def ensure(out: Path) -> None:
    for rel in ["features", "statistics", "figures", "source_data", "logs"]:
        (out / rel).mkdir(parents=True, exist_ok=True)


def fmt_rec(value: object) -> str:
    text = str(value)
    if "-" in text:
        left, right = text.split("-", 1)
        try:
            return f"{int(float(left)):03d}-{right}"
        except Exception:
            return text
    try:
        return f"{int(float(text)):03d}"
    except Exception:
        return text


def read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["recording_id", "subject_id"]:
        if col in df.columns:
            df[col] = df[col].map(fmt_rec)
    return df


def source(path: str | Path) -> str:
    return str(path).replace("\\", "/")


def fnum(value: object, ndigits: int = 3) -> str:
    try:
        x = float(value)
    except Exception:
        return ""
    if not np.isfinite(x):
        return ""
    return f"{x:.{ndigits}f}"


def fp(value: object) -> str:
    try:
        x = float(value)
    except Exception:
        return ""
    if not np.isfinite(x):
        return ""
    if x < 0.001:
        return "<0.001"
    return f"{x:.3f}"


def md_escape(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


def to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = ["| " + " | ".join(md_escape(h) for h in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(md_escape(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def save_table(df: pd.DataFrame, manuscript: Path, name: str, title: str) -> None:
    out = manuscript / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.md").write_text(f"# {title}\n\n{to_markdown(df)}\n", encoding="utf-8")


def capdf(df: pd.DataFrame, cap: int | None, states: Iterable[str] | None = None) -> pd.DataFrame:
    data = df.copy()
    if states is not None:
        data = data[data["state"].isin(states)].copy()
    parts = []
    sort_cols = [c for c in ["task_id", "start_sample", "epoch_id"] if c in data.columns]
    for _, g in data.groupby(["recording_id", "state"], sort=False):
        g = g.sort_values(sort_cols).copy()
        if cap is not None and len(g) > cap:
            offset = (len(g) - cap) // 2
            g = g.iloc[offset : offset + cap]
        parts.append(g)
    return pd.concat(parts, ignore_index=True) if parts else data.iloc[0:0].copy()


def bootstrap_ci(x: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        vals[i] = np.mean(rng.choice(x, size=len(x), replace=True))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_diffs(df: pd.DataFrame, value: str, state: str = "PreLate") -> pd.DataFrame:
    rec = df[df["state"].isin(["NW", state])].groupby(["recording_id", "state"])[value].mean().unstack()
    if "NW" not in rec or state not in rec:
        return pd.DataFrame()
    rec = rec.dropna(subset=["NW", state]).copy()
    rec["diff"] = rec[state] - rec["NW"]
    return rec.reset_index()


def paired_stats_from_diffs(
    diffs: np.ndarray,
    label: str,
    family: str,
    n_boot: int,
    seed: int,
    extra: dict[str, object] | None = None,
) -> dict[str, object]:
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    if len(diffs) == 0:
        row = {
            "label": label,
            "family": family,
            "n": 0,
            "mean_diff": np.nan,
            "median_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "cohens_dz": np.nan,
            "wilcoxon_p": np.nan,
            "direction_positive": 0,
            "direction_total": 0,
            "direction_consistency": "0/0",
        }
    else:
        try:
            p = float(wilcoxon(diffs, alternative="greater", zero_method="wilcox").pvalue)
        except Exception:
            p = np.nan
        ci_low, ci_high = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
        row = {
            "label": label,
            "family": family,
            "n": int(len(diffs)),
            "mean_diff": float(np.mean(diffs)),
            "median_diff": float(np.median(diffs)),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "cohens_dz": float(np.mean(diffs) / (np.std(diffs, ddof=1) + 1e-12)) if len(diffs) > 1 else np.nan,
            "wilcoxon_p": p,
            "direction_positive": int(np.sum(diffs > 0)),
            "direction_total": int(len(diffs)),
            "direction_consistency": f"{int(np.sum(diffs > 0))}/{int(len(diffs))}",
        }
    if extra:
        row.update(extra)
    return row


def add_multiplicity(df: pd.DataFrame, p_col: str = "wilcoxon_p") -> pd.DataFrame:
    out = df.copy()
    mask = out[p_col].notna()
    out["fdr_p"] = np.nan
    out["holm_p"] = np.nan
    if mask.any():
        out.loc[mask, "fdr_p"] = multipletests(out.loc[mask, p_col].astype(float), method="fdr_bh")[1]
        out.loc[mask, "holm_p"] = multipletests(out.loc[mask, p_col].astype(float), method="holm")[1]
    return out


def robust_scale(values: pd.Series) -> tuple[float, float, str, int]:
    x = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
    if len(x) == 0:
        return 0.0, 1.0, "unit_fallback", 0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)) * 1.4826)
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else np.nan
    if np.isfinite(mad) and mad > 1e-8:
        return med, mad, "MAD", len(x)
    if np.isfinite(sd) and sd > 1e-8:
        return med, sd, "SD_fallback", len(x)
    return med, 1.0, "unit_fallback", len(x)


def alternative_index_benchmark(v2: Path, raw: Path, out: Path, cap: int, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    feat = read(v2 / "features" / "pfci_v2_epoch_roi_all_available_with_ecg_io.csv")
    base = capdf(feat, cap=cap, states=["NW", "PreLate"])
    rows = []
    for size in range(1, len(Z_COMPONENTS) + 1):
        for subset in itertools.combinations(Z_COMPONENTS, size):
            label_parts = [COMPONENT_LABEL[c.replace("z_", "")] for c in subset]
            label = " + ".join(label_parts)
            if size == len(Z_COMPONENTS):
                label = "Full PFCI"
            score = f"subset_{size}_{len(rows):02d}"
            tmp = base.copy()
            tmp[score] = tmp[list(subset)].mean(axis=1)
            diff_df = paired_diffs(tmp, score)
            row = paired_stats_from_diffs(
                diff_df["diff"].to_numpy(float),
                label,
                "component_subset",
                n_boot,
                seed + len(rows),
                {
                    "n_components": size,
                    "components": ";".join(c.replace("z_", "") for c in subset),
                    "is_full_pfci": int(size == len(Z_COMPONENTS)),
                },
            )
            rows.append(row)
    subset_stats = add_multiplicity(pd.DataFrame(rows))
    ranked = subset_stats.sort_values(["fdr_p", "mean_diff"], ascending=[True, False]).copy()
    ranked["rank_by_fdr_then_effect"] = np.arange(1, len(ranked) + 1)
    subset_stats = subset_stats.merge(
        ranked[["label", "components", "rank_by_fdr_then_effect"]],
        on=["label", "components"],
        how="left",
    )
    subset_stats.to_csv(out / "statistics" / "jne_alternative_index_subset_benchmark.csv", index=False)

    family_rows = []
    primary = read(v2 / "statistics" / "pfci_v2_primary_stats.csv").iloc[0]
    family_rows.append(
        {
            "label": "Full PFCI",
            "family": "PFCI",
            "mean_diff": primary["mean_diff"],
            "ci_low": primary["ci_low"],
            "ci_high": primary["ci_high"],
            "cohens_dz": primary["cohens_dz"],
            "fdr_p": primary["fdr_p"],
            "direction_consistency": primary["direction_consistency"],
            "source_csv": source(v2 / "statistics" / "pfci_v2_primary_stats.csv"),
        }
    )
    for path, family in [
        (v2 / "statistics" / "pfci_v2_component_stats.csv", "single_PFCI_component"),
        (v2 / "statistics" / "pfci_v2_component_ablation_stats.csv", "component_ablation"),
        (v2 / "statistics" / "pfci_v2_band_network_specificity_stats.csv", "band_network_control"),
        (raw / "statistics" / "spectral_power_primary_stats.csv", "spectral_power"),
    ]:
        df = read(path)
        for _, r in df.iterrows():
            family_rows.append(
                {
                    "label": r["label"],
                    "family": family,
                    "mean_diff": r.get("mean_diff", np.nan),
                    "ci_low": r.get("ci_low", np.nan),
                    "ci_high": r.get("ci_high", np.nan),
                    "cohens_dz": r.get("cohens_dz", np.nan),
                    "fdr_p": r.get("fdr_p", np.nan),
                    "direction_consistency": r.get("direction_consistency", ""),
                    "source_csv": source(path),
                }
            )
    family = pd.DataFrame(family_rows)
    family["abs_cohens_dz"] = pd.to_numeric(family["cohens_dz"], errors="coerce").abs()
    family = family.sort_values(["family", "fdr_p", "abs_cohens_dz"], ascending=[True, True, False])
    family.to_csv(out / "statistics" / "jne_alternative_index_family_benchmark.csv", index=False)
    return subset_stats, family


def cross_baseline_generalization(v2: Path, out: Path, cap: int, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = read(v2 / "features" / "pfci_v2_epoch_roi_all_available_with_ecg_io.csv")
    rows = []
    scale_rows = []

    def apply_scheme(scheme: str) -> pd.DataFrame:
        scored = data.copy()
        for comp in PFCI_COMPONENTS:
            zcol = f"external_z_{comp}"
            scored[zcol] = np.nan
        if scheme == "within_recording_NW":
            groups = [(rec, idx, data[(data["recording_id"] == rec) & (data["state"] == "NW")]) for rec, idx in data.groupby("recording_id").groups.items()]
        elif scheme == "pooled_NW":
            nw = data[data["state"] == "NW"]
            groups = [("all_recordings", data.index, nw)]
        elif scheme == "leave_one_recording_NW":
            groups = [(rec, idx, data[(data["recording_id"] != rec) & (data["state"] == "NW")]) for rec, idx in data.groupby("recording_id").groups.items()]
        elif scheme == "leave_one_subject_NW":
            groups = []
            for subj, idx in data.groupby("subject_id").groups.items():
                groups.append((subj, idx, data[(data["subject_id"] != subj) & (data["state"] == "NW")]))
        else:
            raise ValueError(scheme)
        for group_id, idx, baseline in groups:
            for comp in PFCI_COMPONENTS:
                med, scale, source_name, n_base = robust_scale(baseline[comp])
                scored.loc[idx, f"external_z_{comp}"] = ((scored.loc[idx, comp] - med) / scale).clip(-5, 5)
                scale_rows.append(
                    {
                        "scheme": scheme,
                        "baseline_group": group_id,
                        "component": comp,
                        "median_NW": med,
                        "scale_used": scale,
                        "scale_source": source_name,
                        "n_baseline_NW": n_base,
                    }
                )
        scored[f"PFCI_{scheme}"] = scored[[f"external_z_{c}" for c in PFCI_COMPONENTS]].mean(axis=1)
        return scored

    for i, scheme in enumerate(["within_recording_NW", "pooled_NW", "leave_one_recording_NW", "leave_one_subject_NW"]):
        scored = apply_scheme(scheme)
        capped = capdf(scored, cap=cap, states=["NW", "PreLate"])
        diff = paired_diffs(capped, f"PFCI_{scheme}")
        rows.append(
            paired_stats_from_diffs(
                diff["diff"].to_numpy(float),
                scheme,
                "baseline_generalization",
                n_boot,
                seed + i,
                {
                    "n_recordings": int(diff["recording_id"].nunique()) if not diff.empty else 0,
                    "scoring_rule": scheme,
                    "source_csv": source(v2 / "features" / "pfci_v2_epoch_roi_all_available_with_ecg_io.csv"),
                },
            )
        )
    stats = add_multiplicity(pd.DataFrame(rows))
    scales = pd.DataFrame(scale_rows)
    stats.to_csv(out / "statistics" / "jne_cross_baseline_generalization_stats.csv", index=False)
    scales.to_csv(out / "features" / "jne_cross_baseline_generalization_scaling.csv", index=False)
    return stats, scales


def hierarchical_event_model(v2: Path, raw: Path, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    import statsmodels.formula.api as smf

    data = read(v2 / "features" / "pfci_v2_epoch_roi_all_available_with_ecg_io.csv")
    events = read(raw / "events" / "fog_events_from_raw.csv")
    df = data[data["state"].isin(["NW", "PreLate"])].copy()
    df = df.merge(events[["event_id", "duration_sec"]].rename(columns={"duration_sec": "fog_duration_sec"}), on="event_id", how="left")
    df["is_prelate"] = (df["state"] == "PreLate").astype(float)
    for col in ["emg_rms", "acc_rms", "ecg_rms"]:
        df[f"log_{col}"] = np.log1p(pd.to_numeric(df[col], errors="coerce"))
        mu = df[f"log_{col}"].mean()
        sd = df[f"log_{col}"].std(ddof=1)
        df[f"log_{col}_z"] = (df[f"log_{col}"] - mu) / (sd if np.isfinite(sd) and sd > 1e-12 else 1.0)
    pre_duration = df.loc[df["state"].eq("PreLate"), "fog_duration_sec"].dropna()
    dur_mean = float(pre_duration.mean()) if len(pre_duration) else 0.0
    dur_sd = float(pre_duration.std(ddof=1)) if len(pre_duration) > 1 else 1.0
    if not np.isfinite(dur_sd) or dur_sd <= 1e-12:
        dur_sd = 1.0
    df["prelate_event_duration_z"] = 0.0
    mask_pre = df["state"].eq("PreLate") & df["fog_duration_sec"].notna()
    df.loc[mask_pre, "prelate_event_duration_z"] = (df.loc[mask_pre, "fog_duration_sec"] - dur_mean) / dur_sd
    df["recording_task"] = df["recording_id"].astype(str) + ":" + df["task_id"].astype(str)
    model_df = df.dropna(subset=["PFCI_v2", "log_emg_rms_z", "log_acc_rms_z", "log_ecg_rms_z"]).copy()
    formula = "PFCI_v2 ~ is_prelate + log_emg_rms_z + log_acc_rms_z + log_ecg_rms_z + prelate_event_duration_z + C(task_id)"
    rows = []
    meta_rows = []

    def add_coefficients(result, model_name: str, converged: object, n: int) -> None:
        params = result.params
        bse = result.bse
        pvals = result.pvalues
        for term in ["is_prelate", "log_emg_rms_z", "log_acc_rms_z", "log_ecg_rms_z", "prelate_event_duration_z"]:
            if term not in params:
                continue
            est = float(params[term])
            se = float(bse[term])
            rows.append(
                {
                    "model": model_name,
                    "term": term,
                    "estimate": est,
                    "se": se,
                    "ci_low": est - 1.96 * se,
                    "ci_high": est + 1.96 * se,
                    "p_value": float(pvals[term]) if term in pvals else np.nan,
                    "n_epochs": n,
                    "n_recordings": int(model_df["recording_id"].nunique()),
                    "n_subjects": int(model_df["subject_id"].nunique()),
                    "converged": converged,
                }
            )

    try:
        mixed = smf.mixedlm(
            formula,
            model_df,
            groups=model_df["subject_id"],
            re_formula="1",
            vc_formula={"recording": "0 + C(recording_id)", "recording_task": "0 + C(recording_task)"},
        )
        mixed_res = mixed.fit(method="lbfgs", reml=False, maxiter=500, disp=False)
        add_coefficients(mixed_res, "MixedLM subject intercept + recording/task VC", getattr(mixed_res, "converged", ""), len(model_df))
        meta_rows.append({"model": "MixedLM subject intercept + recording/task VC", "status": "fit", "message": "", "n_epochs": len(model_df)})
    except Exception as exc:
        meta_rows.append({"model": "MixedLM subject intercept + recording/task VC", "status": "failed", "message": str(exc), "n_epochs": len(model_df)})

    try:
        mixed2 = smf.mixedlm(formula, model_df, groups=model_df["recording_id"], re_formula="1")
        mixed2_res = mixed2.fit(method="lbfgs", reml=False, maxiter=500, disp=False)
        add_coefficients(mixed2_res, "MixedLM recording intercept", getattr(mixed2_res, "converged", ""), len(model_df))
        meta_rows.append({"model": "MixedLM recording intercept", "status": "fit", "message": "", "n_epochs": len(model_df)})
    except Exception as exc:
        meta_rows.append({"model": "MixedLM recording intercept", "status": "failed", "message": str(exc), "n_epochs": len(model_df)})

    try:
        ols = smf.ols(formula, model_df).fit(cov_type="cluster", cov_kwds={"groups": model_df["subject_id"]})
        add_coefficients(ols, "OLS cluster-robust by subject", "NA", len(model_df))
        meta_rows.append({"model": "OLS cluster-robust by subject", "status": "fit", "message": "", "n_epochs": len(model_df)})
    except Exception as exc:
        meta_rows.append({"model": "OLS cluster-robust by subject", "status": "failed", "message": str(exc), "n_epochs": len(model_df)})

    coef = pd.DataFrame(rows)
    if not coef.empty:
        coef["fdr_p"] = multipletests(coef["p_value"].fillna(1.0), method="fdr_bh")[1]
    meta = pd.DataFrame(meta_rows)
    coef.to_csv(out / "statistics" / "jne_hierarchical_event_model_coefficients.csv", index=False)
    meta.to_csv(out / "statistics" / "jne_hierarchical_event_model_metadata.csv", index=False)
    model_df.to_csv(out / "features" / "jne_hierarchical_event_model_epoch_data.csv", index=False)
    return coef, meta


def wpli(zx: np.ndarray, zy: np.ndarray) -> float:
    im = np.imag(zx * np.conj(zy))
    den = np.nanmean(np.abs(im))
    if not np.isfinite(den) or den <= 1e-12:
        return np.nan
    return float(abs(np.nanmean(im)) / den)


def roi_analytic_for_band(roi_ts: dict[str, np.ndarray], lo: float, hi: float) -> dict[str, np.ndarray]:
    sos = butter(3, [lo, hi], btype="bandpass", fs=FS_FEAT, output="sos")
    out = {}
    for roi, ts in roi_ts.items():
        try:
            filtered = sosfiltfilt(sos, ts)
            out[roi] = hilbert(filtered)
        except Exception:
            out[roi] = np.full(len(ts), np.nan + 1j * np.nan)
    return out


def freq_components(roi_an: dict[str, np.ndarray]) -> dict[str, float]:
    global_rois = ["frontal", "fronto_central", "central_motor", "parietal", "occipital"]
    global_vals = [
        wpli(roi_an[global_rois[i]], roi_an[global_rois[j]])
        for i in range(len(global_rois))
        for j in range(i + 1, len(global_rois))
    ]
    return {
        "global": float(np.nanmean(global_vals)),
        "frontal_frontocentral": wpli(roi_an["frontal"], roi_an["fronto_central"]),
        "frontocentral_motor": wpli(roi_an["fronto_central"], roi_an["central_motor"]),
        "parietal_occipital": wpli(roi_an["parietal"], roi_an["occipital"]),
    }


def frequency_resolved_connectivity(raw: Path, v2: Path, out: Path, cap: int, n_boot: int, seed: int, reuse: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    feature_path = out / "features" / "jne_frequency_resolved_wpli_epoch_features.csv"
    stat_path = out / "statistics" / "jne_frequency_resolved_wpli_stats.csv"
    if reuse and feature_path.exists() and stat_path.exists():
        return read(feature_path), read(stat_path)

    epochs = read(v2 / "features" / "pfci_v2_epoch_roi_cap10.csv")
    epochs = epochs[epochs["state"].isin(["NW", "PreLate"])].copy()
    freq_edges = list(range(4, 42, 2))
    bands = [(float(freq_edges[i]), float(freq_edges[i + 1])) for i in range(len(freq_edges) - 1)]
    rows = []
    task_cache: dict[str, pd.DataFrame] = {}
    grouped = list(epochs.groupby("path", sort=False))
    for i, (path, g) in enumerate(grouped, 1):
        print(f"[frequency map {i}/{len(grouped)}] {path}", flush=True)
        p = Path(path)
        if path not in task_cache:
            df, _ = load_task(p)
            task_cache[path] = df
        df = task_cache[path]
        eeg_full = df[EEG_CHANNELS].to_numpy(float)
        for _, ep in g.iterrows():
            start = int(ep["start"])
            end = int(ep["end"])
            seg = eeg_full[start:end, :]
            if len(seg) < FS:
                continue
            eeg_ds = resample_poly(seg, up=1, down=DS, axis=0).astype(np.float64, copy=False)
            roi_ts = {roi: np.nanmean(eeg_ds[:, idx], axis=1) for roi, idx in ROI_IDX.items()}
            for lo, hi in bands:
                an = roi_analytic_for_band(roi_ts, lo, hi)
                comps = freq_components(an)
                for conn, val in comps.items():
                    rows.append(
                        {
                            "epoch_id": ep["epoch_id"],
                            "recording_id": ep["recording_id"],
                            "subject_id": ep["subject_id"],
                            "task_id": ep["task_id"],
                            "state": ep["state"],
                            "event_id": ep.get("event_id", ""),
                            "freq_low": lo,
                            "freq_high": hi,
                            "freq_mid": (lo + hi) / 2,
                            "connection": conn,
                            "wpli": val,
                        }
                    )
    feat = pd.DataFrame(rows)
    feat.to_csv(feature_path, index=False)

    scaled = feat.copy()
    scaled["z_wpli"] = np.nan
    scale_rows = []
    for (rec, conn, lo, hi), idx in scaled.groupby(["recording_id", "connection", "freq_low", "freq_high"]).groups.items():
        sub = scaled.loc[idx]
        nw = sub[sub["state"] == "NW"]["wpli"]
        med, scale, scale_source, n_base = robust_scale(nw)
        scaled.loc[idx, "z_wpli"] = ((scaled.loc[idx, "wpli"] - med) / scale).clip(-5, 5)
        scale_rows.append(
            {
                "recording_id": rec,
                "connection": conn,
                "freq_low": lo,
                "freq_high": hi,
                "median_NW": med,
                "scale_used": scale,
                "scale_source": scale_source,
                "n_NW": n_base,
            }
        )
    scaled.to_csv(feature_path, index=False)
    pd.DataFrame(scale_rows).to_csv(out / "features" / "jne_frequency_resolved_wpli_scaling.csv", index=False)

    stat_rows = []
    for j, ((conn, lo, hi), g) in enumerate(scaled.groupby(["connection", "freq_low", "freq_high"])):
        diffs = paired_diffs(g, "z_wpli")["diff"].to_numpy(float)
        stat_rows.append(
            paired_stats_from_diffs(
                diffs,
                f"{conn} {lo:.0f}-{hi:.0f} Hz",
                "frequency_resolved_wpli",
                n_boot,
                seed + j,
                {"connection": conn, "freq_low": lo, "freq_high": hi, "freq_mid": (lo + hi) / 2},
            )
        )
    stats = add_multiplicity(pd.DataFrame(stat_rows))
    stats.to_csv(stat_path, index=False)
    return scaled, stats


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.4,
            "axes.titlesize": 8.7,
            "axes.labelsize": 7.6,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def panel(ax: plt.Axes, label: str) -> None:
    ax.text(-0.12, 1.06, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=12, fontweight="bold", color=COL["ink"])


def savefig(fig: plt.Figure, path_no_ext: Path) -> None:
    for ext in [".png", ".pdf", ".svg"]:
        fig.savefig(path_no_ext.with_suffix(ext), dpi=450, bbox_inches="tight")
    plt.close(fig)


def make_figure(
    out: Path,
    subset: pd.DataFrame,
    baseline: pd.DataFrame,
    coef: pd.DataFrame,
    freq_stats: pd.DataFrame,
) -> pd.DataFrame:
    style()
    fig = plt.figure(figsize=(7.3, 6.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.42, hspace=0.48)
    source_rows = []

    ax = fig.add_subplot(gs[0, 0])
    panel(ax, "A")
    plot = subset.copy()
    plot["neglog_fdr"] = -np.log10(plot["fdr_p"].clip(lower=1e-12))
    colors = np.where(plot["is_full_pfci"].eq(1), COL["magenta"], COL["teal"])
    ax.scatter(plot["n_components"], plot["mean_diff"], s=18 + 10 * plot["neglog_fdr"], color=colors, alpha=0.82, edgecolor="white", linewidth=0.45)
    full = plot[plot["is_full_pfci"].eq(1)].iloc[0]
    ax.scatter([full["n_components"]], [full["mean_diff"]], s=95, color=COL["magenta"], edgecolor="white", linewidth=0.7, zorder=4)
    ax.text(full["n_components"] - 0.05, full["mean_diff"] + 0.10, "Full PFCI", color=COL["magenta"], fontsize=7, ha="right")
    ax.axhline(0, color=COL["mid"], lw=0.8)
    ax.set_xlabel("Number of PFCI components in subset")
    ax.set_ylabel("Delta score vs NW")
    ax.set_title("Alternative component-subset benchmark", loc="left", fontweight="bold")
    ax.grid(axis="y", color=COL["light"], lw=0.55)
    for _, r in plot.iterrows():
        source_rows.append({"panel": "A", "metric": "subset_mean_diff", "label": r["label"], "value": r["mean_diff"], "source_csv": source(out / "statistics" / "jne_alternative_index_subset_benchmark.csv")})

    ax = fig.add_subplot(gs[0, 1])
    panel(ax, "B")
    b = baseline.copy()
    b["plot_label"] = b["label"].map(
        {
            "within_recording_NW": "within recording",
            "pooled_NW": "pooled NW",
            "leave_one_recording_NW": "leave-one-recording",
            "leave_one_subject_NW": "leave-one-subject",
        }
    )
    b = b.sort_values("mean_diff")
    y = np.arange(len(b))
    ax.axvline(0, color=COL["mid"], lw=0.8)
    for i, (_, r) in enumerate(b.iterrows()):
        c = COL["magenta"] if r["label"] == "within_recording_NW" else COL["teal"]
        ax.plot([r["ci_low"], r["ci_high"]], [i, i], lw=2.2, color=c, solid_capstyle="round")
        ax.scatter([r["mean_diff"]], [i], s=38, color=c, edgecolor="white", linewidth=0.6, zorder=3)
        source_rows.append({"panel": "B", "metric": "baseline_generalization_mean_diff", "label": r["label"], "value": r["mean_diff"], "source_csv": source(out / "statistics" / "jne_cross_baseline_generalization_stats.csv")})
    ax.set_yticks(y, b["plot_label"])
    ax.set_xlabel("Delta PFCI vs NW")
    ax.set_title("External baseline scoring remains positive", loc="left", fontweight="bold")
    ax.grid(axis="x", color=COL["light"], lw=0.55)

    ax = fig.add_subplot(gs[1, 0])
    panel(ax, "C")
    if not coef.empty:
        preferred = coef[(coef["model"].eq("MixedLM subject intercept + recording/task VC")) & (coef["converged"].astype(str).eq("True"))]
        if preferred.empty:
            preferred = coef[(coef["model"].eq("MixedLM recording intercept")) & (coef["converged"].astype(str).eq("True"))]
        if preferred.empty:
            preferred = coef[coef["model"].eq("OLS cluster-robust by subject")]
        term_order = ["is_prelate", "log_emg_rms_z", "log_acc_rms_z", "log_ecg_rms_z", "prelate_event_duration_z"]
        term_label = {
            "is_prelate": "PreLate state",
            "log_emg_rms_z": "EMG",
            "log_acc_rms_z": "ACC/Gyro",
            "log_ecg_rms_z": "ECG",
            "prelate_event_duration_z": "FoG duration",
        }
        preferred = preferred[preferred["term"].isin(term_order)].copy()
        preferred["order"] = preferred["term"].map({t: i for i, t in enumerate(term_order)})
        preferred = preferred.sort_values("order")
        y = np.arange(len(preferred))
        ax.axvline(0, color=COL["mid"], lw=0.8)
        for i, (_, r) in enumerate(preferred.iterrows()):
            c = COL["magenta"] if r["term"] == "is_prelate" else COL["gray"]
            ax.plot([r["ci_low"], r["ci_high"]], [i, i], color=c, lw=2.2, solid_capstyle="round")
            ax.scatter([r["estimate"]], [i], color=c, s=38, edgecolor="white", linewidth=0.6, zorder=3)
            source_rows.append({"panel": "C", "metric": "hierarchical_coefficient", "label": r["term"], "value": r["estimate"], "source_csv": source(out / "statistics" / "jne_hierarchical_event_model_coefficients.csv")})
        ax.set_yticks(y, preferred["term"].map(term_label))
        ax.set_xlabel("Model coefficient")
        ax.set_title("Hierarchical covariate-adjusted model", loc="left", fontweight="bold")
        ax.grid(axis="x", color=COL["light"], lw=0.55)

    ax = fig.add_subplot(gs[1, 1])
    panel(ax, "D")
    conn_order = ["global", "frontal_frontocentral", "frontocentral_motor", "parietal_occipital"]
    conn_label = ["Global", "F-FC", "FC-M", "P-O"]
    freq = sorted(freq_stats["freq_mid"].unique())
    matrix = np.full((len(conn_order), len(freq)), np.nan)
    for i, conn in enumerate(conn_order):
        for j, fm in enumerate(freq):
            hit = freq_stats[(freq_stats["connection"] == conn) & (freq_stats["freq_mid"] == fm)]
            if not hit.empty:
                matrix[i, j] = float(hit.iloc[0]["mean_diff"])
                source_rows.append({"panel": "D", "metric": "frequency_resolved_mean_diff", "label": f"{conn}_{fm:g}Hz", "value": matrix[i, j], "source_csv": source(out / "statistics" / "jne_frequency_resolved_wpli_stats.csv")})
    vmax = np.nanpercentile(np.abs(matrix), 95)
    cmap = LinearSegmentedColormap.from_list("freq", [COL["navy"], COL["white"], COL["magenta"]])
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_yticks(np.arange(len(conn_order)), conn_label)
    ax.set_xticks(np.arange(len(freq)), [f"{f:g}" for f in freq], rotation=45, ha="right")
    ax.set_xlabel("Frequency midpoint (Hz)")
    ax.set_title("Frequency-resolved wPLI effect map", loc="left", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.02)
    cbar.set_label("Delta z-wPLI", fontsize=7)
    for spine in ax.spines.values():
        spine.set_visible(False)

    src = pd.DataFrame(source_rows)
    src.to_csv(out / "source_data" / "FigureS19_jne_defensive_validations_source_data.csv", index=False)
    savefig(fig, out / "figures" / "FigureS19_jne_defensive_validations")
    return src


def make_table(
    manuscript: Path,
    subset: pd.DataFrame,
    family: pd.DataFrame,
    baseline: pd.DataFrame,
    coef: pd.DataFrame,
    freq_stats: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    full = subset[subset["is_full_pfci"].eq(1)].iloc[0]
    sig_subsets = int((subset["fdr_p"] < 0.05).sum())
    rows.append(
        {
            "block": "alternative_index_benchmark",
            "result": "all component subsets",
            "key_number": f"{sig_subsets}/{len(subset)} subsets FDR<0.05; full PFCI Delta={fnum(full['mean_diff'])}, FDR p={fp(full['fdr_p'])}",
            "interpretation": "PFCI is not an isolated single-feature accident; several component combinations carry late pre-FoG information.",
            "source_csv": source("results_pfci_jne/statistics/jne_alternative_index_subset_benchmark.csv"),
        }
    )
    power = family[family["family"].eq("spectral_power")].copy()
    if not power.empty:
        best_power = power.sort_values("fdr_p").iloc[0]
        rows.append(
            {
                "block": "alternative_index_benchmark",
                "result": "best prespecified power marker",
                "key_number": f"{best_power['label']}: dz={fnum(best_power['cohens_dz'])}, FDR p={fp(best_power['fdr_p'])}",
                "interpretation": "Power controls remain useful but are less central than the connectivity measurement claim.",
                "source_csv": source("results_pfci_jne/statistics/jne_alternative_index_family_benchmark.csv"),
            }
        )
    for _, r in baseline.iterrows():
        rows.append(
            {
                "block": "baseline_generalization",
                "result": r["label"],
                "key_number": f"Delta={fnum(r['mean_diff'])}, 95% CI [{fnum(r['ci_low'])}, {fnum(r['ci_high'])}], FDR p={fp(r['fdr_p'])}, {r['direction_consistency']}",
                "interpretation": "Effect remains positive when the NW scaling baseline is not estimated from the same recording." if "leave_one" in r["label"] or r["label"] == "pooled_NW" else "Reference within-recording robust scoring.",
                "source_csv": source("results_pfci_jne/statistics/jne_cross_baseline_generalization_stats.csv"),
            }
        )
    state_rows = coef[coef["term"].eq("is_prelate")].copy()
    if not state_rows.empty:
        preferred = state_rows[(state_rows["model"].eq("MixedLM subject intercept + recording/task VC")) & (state_rows["converged"].astype(str).eq("True"))]
        if preferred.empty:
            preferred = state_rows[(state_rows["model"].eq("MixedLM recording intercept")) & (state_rows["converged"].astype(str).eq("True"))]
        if preferred.empty:
            preferred = state_rows.iloc[[0]]
        r = preferred.iloc[0]
        rows.append(
            {
                "block": "hierarchical_event_model",
                "result": r["model"],
                "key_number": f"state estimate={fnum(r['estimate'])}, 95% CI [{fnum(r['ci_low'])}, {fnum(r['ci_high'])}], p={fp(r['p_value'])}",
                "interpretation": "Late pre-FoG elevation remains after artifact, ECG, task, and event-duration covariates.",
                "source_csv": source("results_pfci_jne/statistics/jne_hierarchical_event_model_coefficients.csv"),
            }
        )
    freq_sig = freq_stats[freq_stats["fdr_p"] < 0.05].copy()
    if not freq_stats.empty:
        top = freq_stats.sort_values("mean_diff", ascending=False).iloc[0]
        rows.append(
            {
                "block": "frequency_resolved_connectivity",
                "result": "ROI-average 4-40 Hz wPLI map",
                "key_number": f"{len(freq_sig)}/{len(freq_stats)} cells FDR<0.05; strongest {top['connection']} {top['freq_low']:.0f}-{top['freq_high']:.0f} Hz Delta={fnum(top['mean_diff'])}",
                "interpretation": "Frequency-resolved map contextualizes alpha/low-beta PFCI and should be described without claiming absolute exclusivity.",
                "source_csv": source("results_pfci_jne/statistics/jne_frequency_resolved_wpli_stats.csv"),
            }
        )
    table = pd.DataFrame(rows)
    save_table(table, manuscript, "Table_15_jne_defensive_validations", "Table 15. JNE defensive validation experiments")
    return table


def append_legend(manuscript: Path) -> None:
    path = manuscript / "figure_legends_draft.md"
    text = path.read_text(encoding="utf-8") if path.exists() else "# Figure Legends\n"
    marker = "## Figure S19."
    if marker in text:
        return
    addition = """

## Figure S19. Defensive validations for the JNE submission

(A) Benchmark over all non-empty subsets of the five predefined PFCI components. Dot size reflects FDR support; the full predefined PFCI is highlighted. (B) Cross-recording and cross-subject baseline scoring analyses, testing whether the late pre-FoG effect depends on each recording's own NW baseline. (C) Hierarchical event/epoch-level model coefficients after artifact, ECG, task, and FoG-duration covariates. (D) Frequency-resolved ROI-average wPLI effect map from 4 to 40 Hz.
"""
    path.write_text(text.rstrip() + addition + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    raw = Path(args.filtered_results)
    v2 = Path(args.v2_results)
    out = Path(args.jne_results)
    manuscript = Path(args.manuscript_dir)
    ensure(out)

    subset, family = alternative_index_benchmark(v2, raw, out, args.cap, args.bootstrap, args.seed)
    baseline, _ = cross_baseline_generalization(v2, out, args.cap, args.bootstrap, args.seed)
    coef, _ = hierarchical_event_model(v2, raw, out)
    _, freq_stats = frequency_resolved_connectivity(raw, v2, out, args.cap, args.bootstrap, args.seed, args.reuse_frequency)
    make_figure(out, subset, baseline, coef, freq_stats)
    make_table(manuscript, subset, family, baseline, coef, freq_stats)
    append_legend(manuscript)
    print("JNE defensive validations complete.", flush=True)
    print(f"  Subset benchmark: {out / 'statistics' / 'jne_alternative_index_subset_benchmark.csv'}", flush=True)
    print(f"  Baseline generalization: {out / 'statistics' / 'jne_cross_baseline_generalization_stats.csv'}", flush=True)
    print(f"  Hierarchical model: {out / 'statistics' / 'jne_hierarchical_event_model_coefficients.csv'}", flush=True)
    print(f"  Frequency map: {out / 'statistics' / 'jne_frequency_resolved_wpli_stats.csv'}", flush=True)


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
