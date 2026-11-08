"""Second-wave validation analyses that read and write PFCI result tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from .config import EEG_CHANNELS, FS, GLOBAL_ROIS, PLOT_ROIS, SEED, add, core, v2
from .stats import (
    adjust,
    capdf,
    load_v2_all,
    load_v2_cap,
    paired_stats_from_diffs,
    recording_diffs,
    score_with_baseline,
    subject_from_recording,
)

def make_pseudo_candidates(raw_results: Path, out: Path, clip: float) -> pd.DataFrame:
    feature_path = out / "features" / "pfci_v2_pseudo_onset_all_candidates.csv"
    baseline = pd.read_csv(out / "features" / "pfci_v2_nw_baseline_parameters_cap10.csv", dtype={"recording_id": str})
    main = load_v2_cap(out)
    eligible = set(recording_diffs(main, "PreLate")["recording_id"].astype(str))
    epochs = pd.read_csv(raw_results / "epochs" / "epoch_index_from_raw.csv", dtype={"recording_id": str, "task_id": str})
    nw = epochs[(epochs["state"] == "NW") & (epochs["recording_id"].astype(str).isin(eligible))].copy()
    rows = []
    for i, (_, row) in enumerate(nw.sort_values(["recording_id", "task_id", "start", "epoch_id"]).iterrows(), 1):
        end = int(row["end"])
        start = end - 2 * FS
        if start < int(row["start"]):
            continue
        data = row.to_dict()
        data.update(
            {
                "epoch_id": f"{row['recording_id']}_{row['task_id']}_PseudoAll_{i:04d}",
                "state": "PseudoPre",
                "event_id": "pseudo_onset",
                "start": start,
                "end": end,
                "start_sample": start,
                "end_sample": end,
                "duration_sec": 2.0,
            }
        )
        rows.append(data)
    pseudo_epochs = pd.DataFrame(rows)
    pseudo = add.compute_rows_from_epochs(
        pseudo_epochs, {"alpha": add.BAND_DEFS["alpha"], "low_beta": add.BAND_DEFS["low_beta"]}
    )
    pseudo = add.pfci_from_baseline(pseudo, baseline, score_name="PFCI_v2")
    pseudo = core.fill_artifact_metrics(pseudo)
    pseudo["subject_id_clean"] = pseudo["recording_id"].apply(subject_from_recording)
    pseudo.to_csv(feature_path, index=False)
    return pseudo


def matched_pseudo_permutation(raw_results: Path, out: Path, n_perm: int, clip: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pseudo = make_pseudo_candidates(raw_results, out, clip)
    data = load_v2_all(out)
    capped = capdf(data, ["NW", "PreLate"], 10)
    real_rec = recording_diffs(capped, "PreLate", "PFCI_v2")
    observed = float(real_rec["diff"].mean())
    nw_mean = capped[capped["state"] == "NW"].groupby("recording_id")["PFCI_v2"].mean()
    pre = capped[capped["state"] == "PreLate"].dropna(subset=["emg_rms", "acc_rms", "PFCI_v2"]).copy()
    pseudo = pseudo.dropna(subset=["emg_rms", "acc_rms", "PFCI_v2"]).copy()
    rng = np.random.default_rng(SEED)
    null_rows = []
    rec_rows = []

    for perm in range(n_perm):
        perm_diffs = []
        for rec, pre_rec in pre.groupby("recording_id"):
            cand_all = pseudo[pseudo["recording_id"].astype(str) == str(rec)].copy()
            if cand_all.empty or rec not in nw_mean.index:
                continue
            sampled = []
            for _, prow in pre_rec.iterrows():
                cand = cand_all[cand_all["task_id"].astype(str) == str(prow["task_id"])]
                if cand.empty:
                    cand = cand_all
                px = np.array([np.log1p(prow["emg_rms"]), np.log1p(prow["acc_rms"])], dtype=float)
                cx = np.column_stack([np.log1p(cand["emg_rms"].to_numpy(float)), np.log1p(cand["acc_rms"].to_numpy(float))])
                scale = np.nanstd(np.vstack([cx, px]), axis=0)
                scale[~np.isfinite(scale) | (scale < 1e-9)] = 1.0
                dist = np.linalg.norm((cx - px) / scale, axis=1)
                nearest = np.argsort(dist)[: min(5, len(dist))]
                weights = np.exp(-dist[nearest] / (np.nanmedian(dist[nearest]) + 1e-9))
                weights = weights / weights.sum()
                choice = int(rng.choice(nearest, p=weights))
                sampled.append(float(cand.iloc[choice]["PFCI_v2"]))
            if sampled:
                perm_diffs.append(float(np.mean(sampled) - nw_mean.loc[rec]))
        null_rows.append({"perm_id": perm + 1, "pseudo_mean_diff": float(np.mean(perm_diffs)), "n_recordings": len(perm_diffs)})

    null = pd.DataFrame(null_rows)
    p_perm = float((np.sum(null["pseudo_mean_diff"] >= observed) + 1) / (len(null) + 1))
    for rec, row in real_rec.set_index("recording_id").iterrows():
        cand = pseudo[pseudo["recording_id"].astype(str) == str(rec)]
        rec_rows.append(
            {
                "recording_id": rec,
                "real_diff": float(row["diff"]),
                "candidate_pseudo_epochs": int(len(cand)),
                "pseudo_candidate_mean_diff": float(cand["PFCI_v2"].mean() - nw_mean.loc[rec]) if rec in nw_mean.index and not cand.empty else np.nan,
            }
        )
    summary = pd.DataFrame(
        [
            {
                "label": "Real PreLate mean difference vs artifact-matched pseudo-onset null",
                "observed_mean_diff": observed,
                "pseudo_null_mean": float(null["pseudo_mean_diff"].mean()),
                "pseudo_null_ci_low": float(null["pseudo_mean_diff"].quantile(0.025)),
                "pseudo_null_ci_high": float(null["pseudo_mean_diff"].quantile(0.975)),
                "permutation_p": p_perm,
                "n_permutations": int(len(null)),
                "n_recordings_observed": int(len(real_rec)),
            }
        ]
    )
    return summary, null, pd.DataFrame(rec_rows)


def event_gap_table(raw_results: Path) -> pd.DataFrame:
    events = pd.read_csv(raw_results / "events" / "fog_events_from_raw.csv", dtype={"recording_id": str, "task_id": str})
    rows = []
    for _, group in events.sort_values(["recording_id", "task_id", "onset_sample"]).groupby(["recording_id", "task_id"]):
        prev_offset = None
        for _, ev in group.iterrows():
            if prev_offset is None:
                pre_gap = float(ev["onset_sample"] / FS)
            else:
                pre_gap = float((ev["onset_sample"] - prev_offset) / FS)
            item = ev.to_dict()
            item["pre_clean_gap_sec"] = pre_gap
            item["subject_id_clean"] = subject_from_recording(ev["recording_id"])
            rows.append(item)
            prev_offset = int(ev["offset_sample"])
    return pd.DataFrame(rows)


def strict_event_sensitivity(raw_results: Path, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_v2_all(out)
    events = event_gap_table(raw_results)
    configs = [
        ("pre>=5s, FoG>=1s", 5, 1),
        ("pre>=10s, FoG>=1s", 10, 1),
        ("pre>=5s, FoG>=2s", 5, 2),
        ("pre>=10s, FoG>=2s", 10, 2),
        ("pre>=15s, FoG>=2s", 15, 2),
    ]
    rows = []
    event_rows = []
    nw = data[data["state"] == "NW"].copy()
    for label, pre_gap, min_dur in configs:
        eligible = events[(events["pre_clean_gap_sec"] >= pre_gap) & (events["duration_sec"] >= min_dur)].copy()
        event_rows.extend(
            eligible.assign(config=label, min_pre_clean_gap_sec=pre_gap, min_fog_duration_sec=min_dur).to_dict("records")
        )
        pre = data[(data["state"] == "PreLate") & (data["event_id"].isin(eligible["event_id"]))].copy()
        tmp = capdf(pd.concat([nw, pre], ignore_index=True), ["NW", "PreLate"], 10)
        diffs = recording_diffs(tmp, "PreLate", "PFCI_v2")["diff"].to_numpy(float)
        row = paired_stats_from_diffs(diffs, label, "strict_event")
        row.update(
            {
                "min_pre_clean_gap_sec": pre_gap,
                "min_fog_duration_sec": min_dur,
                "eligible_events": int(len(eligible)),
                "eligible_recordings": int(eligible["recording_id"].nunique()),
            }
        )
        rows.append(row)
    return adjust(pd.DataFrame(rows)), pd.DataFrame(event_rows)


def nw_distance_table(raw_results: Path, out: Path) -> pd.DataFrame:
    data = load_v2_all(out)
    events = pd.read_csv(raw_results / "events" / "fog_events_from_raw.csv", dtype={"recording_id": str, "task_id": str})
    rows = []
    for _, row in data[data["state"] == "NW"].iterrows():
        ev = events[(events["recording_id"].astype(str) == str(row["recording_id"])) & (events["task_id"].astype(str) == str(row["task_id"]))]
        bounds = np.r_[ev["onset_sample"].to_numpy(float), ev["offset_sample"].to_numpy(float)]
        if len(bounds) == 0:
            dist = np.inf
        else:
            dist = min(
                float(np.min(np.abs(bounds - float(row["start"])))),
                float(np.min(np.abs(bounds - float(row["end"])))),
            ) / FS
        rows.append({"epoch_id": row["epoch_id"], "nearest_event_boundary_sec": dist})
    return pd.DataFrame(rows)


def nw_baseline_sensitivity(raw_results: Path, out: Path, clip: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_v2_all(out)
    nw_dist = nw_distance_table(raw_results, out)
    data = data.merge(nw_dist, on="epoch_id", how="left")
    rows = []
    scored_all = []
    for margin in [10, 15, 20]:
        nw_base = data[(data["state"] == "NW") & (data["nearest_event_boundary_sec"] >= margin)].copy()
        for scope in ["recording", "task"]:
            for scaler in ["robust", "mean_sd"]:
                scored = score_with_baseline(data[data["state"].isin(["NW", "PreLate"])].copy(), nw_base, scope, scaler, clip)
                if scored.empty:
                    continue
                scored = scored[(scored["state"] == "PreLate") | (scored["epoch_id"].isin(nw_base["epoch_id"]))].copy()
                capped = capdf(scored, ["NW", "PreLate"], 10)
                diffs = recording_diffs(capped, "PreLate", "PFCI_baseline_sensitivity")["diff"].to_numpy(float)
                label = f"NW margin {margin}s, {scope}, {scaler}"
                row = paired_stats_from_diffs(diffs, label, "nw_baseline")
                row.update(
                    {
                        "nw_margin_sec": margin,
                        "baseline_scope": scope,
                        "scaler": scaler,
                        "baseline_nw_epochs": int(len(nw_base)),
                        "baseline_recordings": int(nw_base["recording_id"].nunique()),
                    }
                )
                rows.append(row)
                scored["nw_margin_sec"] = margin
                scored["baseline_scope"] = scope
                scored["scaler"] = scaler
                scored_all.append(scored)
    return adjust(pd.DataFrame(rows)), pd.concat(scored_all, ignore_index=True) if scored_all else pd.DataFrame()


def subject_level_stats(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = load_v2_cap(out)
    data["subject_id_clean"] = data["recording_id"].apply(subject_from_recording)
    wide = data[data["state"].isin(["NW", "PreLate"])].groupby(["subject_id_clean", "state"])["PFCI_v2"].mean().unstack()
    wide = wide.dropna(subset=["NW", "PreLate"]).copy()
    wide["diff"] = wide["PreLate"] - wide["NW"]
    stats = adjust(pd.DataFrame([paired_stats_from_diffs(wide["diff"].to_numpy(float), "Subject-level PreLate vs NW", "subject")]))
    loo_rows = []
    for sub in sorted(wide.index.astype(str)):
        diffs = wide.loc[wide.index.astype(str) != sub, "diff"].to_numpy(float)
        row = paired_stats_from_diffs(diffs, f"exclude subject {sub}", "subject_loo")
        row["excluded_subject"] = sub
        loo_rows.append(row)
    return wide.reset_index(), stats, adjust(pd.DataFrame(loo_rows))


def mixed_models_with_artifacts(out: Path) -> pd.DataFrame:
    data = load_v2_cap(out)
    data = data[data["state"].isin(["NW", "PreLate"])].dropna(subset=["PFCI_v2", "emg_rms", "acc_rms"]).copy()
    data["state_binary"] = (data["state"] == "PreLate").astype(int)
    data["log_emg"] = np.log1p(data["emg_rms"])
    data["log_acc"] = np.log1p(data["acc_rms"])
    data["subject_id_clean"] = data["recording_id"].apply(subject_from_recording)
    rows = []
    try:
        import statsmodels.formula.api as smf

        # Supplementary random-intercept model. In this small recording-level
        # dataset, statsmodels may warn that the random-effects covariance is
        # singular, meaning the random-intercept variance is estimated near the
        # boundary and the MixedLM uncertainty should be treated cautiously.
        fit = smf.mixedlm("PFCI_v2 ~ state_binary + log_emg + log_acc", data, groups=data["recording_id"]).fit(
            reml=False, method="lbfgs", maxiter=500, disp=False
        )
        rows.append(
            {
                "model": "MixedLM recording intercept + EMG + ACC",
                "state_estimate": float(fit.params["state_binary"]),
                "state_se": float(fit.bse["state_binary"]),
                "state_p": float(fit.pvalues["state_binary"]),
                "emg_estimate": float(fit.params.get("log_emg", np.nan)),
                "acc_estimate": float(fit.params.get("log_acc", np.nan)),
                "n_epochs": int(len(data)),
                "n_recordings": int(data["recording_id"].nunique()),
                "n_subjects": int(data["subject_id_clean"].nunique()),
                "converged": bool(getattr(fit, "converged", True)),
            }
        )
    except Exception as exc:
        rows.append({"model": "MixedLM recording intercept + EMG + ACC", "state_estimate": np.nan, "state_se": np.nan, "state_p": np.nan, "error": str(exc)})
    try:
        import statsmodels.formula.api as smf

        # Cluster-robust OLS is kept as the more stable artifact-adjusted
        # companion analysis when the MixedLM random-effects fit is fragile.
        fit = smf.ols("PFCI_v2 ~ state_binary + log_emg + log_acc", data).fit(
            cov_type="cluster", cov_kwds={"groups": data["subject_id_clean"]}
        )
        rows.append(
            {
                "model": "OLS cluster-robust by subject + EMG + ACC",
                "state_estimate": float(fit.params["state_binary"]),
                "state_se": float(fit.bse["state_binary"]),
                "state_p": float(fit.pvalues["state_binary"]),
                "emg_estimate": float(fit.params.get("log_emg", np.nan)),
                "acc_estimate": float(fit.params.get("log_acc", np.nan)),
                "n_epochs": int(len(data)),
                "n_recordings": int(data["recording_id"].nunique()),
                "n_subjects": int(data["subject_id_clean"].nunique()),
                "converged": True,
            }
        )
    except Exception as exc:
        rows.append({"model": "OLS cluster-robust by subject + EMG + ACC", "state_estimate": np.nan, "state_se": np.nan, "state_p": np.nan, "error": str(exc)})
    return pd.DataFrame(rows)


def connectivity_metric_value(zx: np.ndarray, zy: np.ndarray, metric: str) -> float:
    im = np.imag(zx * np.conj(zy))
    if metric == "wPLI":
        den = np.mean(np.abs(im))
        return np.nan if not np.isfinite(den) or den <= 1e-12 else float(np.abs(np.mean(im)) / den)
    if metric == "PLI":
        return float(np.abs(np.mean(np.sign(im))))
    if metric == "imaginary_coherence":
        den = np.sqrt(np.mean(np.abs(zx) ** 2) * np.mean(np.abs(zy) ** 2))
        return np.nan if not np.isfinite(den) or den <= 1e-12 else float(np.abs(np.mean(im)) / den)
    raise ValueError(metric)


def components_from_roi_an_metric(roi_an: dict[str, dict[str, np.ndarray]], metric: str) -> dict[str, float]:
    vals = [
        connectivity_metric_value(roi_an["low_beta"][GLOBAL_ROIS[i]], roi_an["low_beta"][GLOBAL_ROIS[j]], metric)
        for i in range(len(GLOBAL_ROIS))
        for j in range(i + 1, len(GLOBAL_ROIS))
    ]
    return {
        "low_beta_global": float(np.nanmean(vals)),
        "low_beta_frontal_frontocentral": connectivity_metric_value(
            roi_an["low_beta"]["frontal"], roi_an["low_beta"]["fronto_central"], metric
        ),
        "low_beta_frontocentral_motor": connectivity_metric_value(
            roi_an["low_beta"]["fronto_central"], roi_an["low_beta"]["central_motor"], metric
        ),
        "alpha_frontal_frontocentral": connectivity_metric_value(
            roi_an["alpha"]["frontal"], roi_an["alpha"]["fronto_central"], metric
        ),
        "alpha_parieto_occipital": connectivity_metric_value(roi_an["alpha"]["parietal"], roi_an["alpha"]["occipital"], metric),
    }


def connectivity_metric_sensitivity(out: Path, clip: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = load_v2_cap(out)
    epoch_cols = [
        c
        for c in ["epoch_id", "recording_id", "subject_id", "task_id", "event_id", "state", "start", "end", "duration_sec", "path", "file_path"]
        if c in base.columns
    ]
    epochs = base[epoch_cols].copy()
    feature_rows = []
    for path, group in epochs.groupby("path"):
        df, _ = core.load_task(Path(path))
        eeg = df[EEG_CHANNELS].to_numpy(float)
        for _, er in group.iterrows():
            seg = eeg[int(er["start"]) : int(er["end"]), :]
            roi_an = add.band_analytic(seg, {"alpha": add.BAND_DEFS["alpha"], "low_beta": add.BAND_DEFS["low_beta"]})
            for metric in ["PLI", "imaginary_coherence"]:
                row = {k: er[k] for k in er.index}
                row["connectivity_metric"] = metric
                row.update(components_from_roi_an_metric(roi_an, metric))
                feature_rows.append(row)
    features = pd.DataFrame(feature_rows)
    stat_rows = []
    scored_parts = []
    for metric, group in features.groupby("connectivity_metric"):
        scored = v2.add_pfci_v2(group.copy(), clip)
        scored.attrs = {}
        scored["connectivity_metric"] = metric
        scored_parts.append(scored)
        diffs = recording_diffs(scored, "PreLate", "PFCI_v2")["diff"].to_numpy(float)
        row = paired_stats_from_diffs(diffs, metric, "connectivity_metric")
        row["connectivity_metric"] = metric
        stat_rows.append(row)
    return pd.concat(scored_parts, ignore_index=True), adjust(pd.DataFrame(stat_rows))


def roi_pair_wpli_map(out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = load_v2_cap(out)
    epochs = base[
        [c for c in ["epoch_id", "recording_id", "subject_id", "task_id", "event_id", "state", "start", "end", "duration_sec", "path", "file_path"] if c in base.columns]
    ].copy()
    rows = []
    for path, group in epochs.groupby("path"):
        df, _ = core.load_task(Path(path))
        eeg = df[EEG_CHANNELS].to_numpy(float)
        for _, er in group.iterrows():
            seg = eeg[int(er["start"]) : int(er["end"]), :]
            roi_an = add.band_analytic(seg, {"alpha": add.BAND_DEFS["alpha"], "low_beta": add.BAND_DEFS["low_beta"]})
            for band in ["alpha", "low_beta"]:
                for i, roi_a in enumerate(PLOT_ROIS):
                    for roi_b in PLOT_ROIS[i + 1 :]:
                        rows.append(
                            {
                                "epoch_id": er["epoch_id"],
                                "recording_id": er["recording_id"],
                                "subject_id": er.get("subject_id", ""),
                                "task_id": er["task_id"],
                                "state": er["state"],
                                "band": band,
                                "roi_a": roi_a,
                                "roi_b": roi_b,
                                "wpli": add.wpli(roi_an[band][roi_a], roi_an[band][roi_b]),
                            }
                        )
    feat = pd.DataFrame(rows)
    stats_rows = []
    for (band, roi_a, roi_b), group in feat.groupby(["band", "roi_a", "roi_b"]):
        diffs = recording_diffs(group.rename(columns={"wpli": "value"}), "PreLate", "value")["diff"].to_numpy(float)
        row = paired_stats_from_diffs(diffs, f"{band} {roi_a}-{roi_b}", "roi_pair_map")
        row.update({"band": band, "roi_a": roi_a, "roi_b": roi_b})
        stats_rows.append(row)
    stats = adjust(pd.DataFrame(stats_rows))
    return feat, stats


def extended_reliability(out: Path) -> pd.DataFrame:
    split = pd.read_csv(out / "statistics" / "pfci_v2_split_half_recording_effects.csv", dtype={"recording_id": str})
    x = split["odd_diff"].to_numpy(float)
    y = split["even_diff"].to_numpy(float)
    if len(split) >= 3:
        pear = pearsonr(x, y)
        spear = spearmanr(x, y)
        r = float(pear.statistic)
        sb = float((2 * r) / (1 + r)) if r > -0.999 else np.nan
    else:
        pear = spear = None
        r = sb = np.nan
    mat = split[["odd_diff", "even_diff"]].to_numpy(float)
    n, k = mat.shape
    grand = np.nanmean(mat)
    row_means = np.nanmean(mat, axis=1)
    col_means = np.nanmean(mat, axis=0)
    msr = k * np.sum((row_means - grand) ** 2) / max(n - 1, 1)
    msc = n * np.sum((col_means - grand) ** 2) / max(k - 1, 1)
    residual = mat - row_means[:, None] - col_means[None, :] + grand
    mse = np.sum(residual**2) / max((n - 1) * (k - 1), 1)
    icc_consistency = float((msr - mse) / (msr + (k - 1) * mse)) if np.isfinite(msr + (k - 1) * mse) and (msr + (k - 1) * mse) != 0 else np.nan
    icc_absolute = (
        float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / max(n, 1)))
        if np.isfinite(msr + (k - 1) * mse + k * (msc - mse) / max(n, 1))
        and (msr + (k - 1) * mse + k * (msc - mse) / max(n, 1)) != 0
        else np.nan
    )
    return pd.DataFrame(
        [
            {
                "metric": "split-half reliability extended",
                "n_recordings": int(n),
                "pearson_r": r,
                "pearson_p": float(pear.pvalue) if pear is not None else np.nan,
                "spearman_r": float(spear.statistic) if spear is not None else np.nan,
                "spearman_p": float(spear.pvalue) if spear is not None else np.nan,
                "spearman_brown_pearson": sb,
                "icc_consistency_2_half": icc_consistency,
                "icc_absolute_2_half": icc_absolute,
                "same_positive_direction": int(np.sum((x > 0) & (y > 0))),
            }
        ]
    )
