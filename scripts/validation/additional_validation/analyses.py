"""Additional validation analyses that read and write PFCI result tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import wilcoxon, pearsonr, spearmanr

from .config import BAND_DEFS, DS, EEG_CHANNELS, FS, FS_FEAT, PFCI_COMPONENTS, core, v2
from .features import band_analytic_from_filtered, components_from_roi_an, compute_rows_from_epochs
from .stats import adjust, bootstrap_ci, capdf, paired_stats_from_diffs, pfci_from_baseline, recording_diffs

def make_pseudo_onset(raw_results: Path, v2_results: Path, clip: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a pseudo-onset negative control from safe NW epochs.

    The real primary analysis asks whether PFCI v2 increases in true PreLate
    windows before FoG. This control creates fake "pre-onset" windows from NW
    epochs and tests whether a similar increase appears when no FoG onset is
    expected.
    """
    # Use the same cap-10 PFCI v2 baseline and primary epoch table as the main
    # analysis, so pseudo-onset scores are on the same scale as real PreLate.
    baseline = pd.read_csv(v2_results / "features" / "pfci_v2_nw_baseline_parameters_cap10.csv")
    main = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_cap10.csv")

    # Restrict the negative control to recordings that contributed to the
    # primary NW-vs-PreLate paired comparison.
    eligible_recordings = set(recording_diffs(main, "PreLate")["recording_id"].astype(str))
    epochs = pd.read_csv(raw_results / "epochs" / "epoch_index_from_raw.csv")
    nw = epochs[epochs["state"] == "NW"].copy()
    nw = nw[nw["recording_id"].astype(str).isin(eligible_recordings)].copy()

    # Use the last 2 seconds of a safe NW epoch as a pseudo-pre-onset window.
    rows = []
    for rec, group in nw.groupby("recording_id"):
        # Mirror the primary cap rule: sort by task/time and keep a centered
        # block of at most 10 NW epochs per recording.
        group = group.sort_values(["task_id", "start", "epoch_id"])
        if len(group) > 10:
            offset = (len(group) - 10) // 2
            group = group.iloc[offset : offset + 10]
        for i, (_, row) in enumerate(group.iterrows(), 1):
            end = int(row["end"])
            start = end - 2 * FS
            if start < int(row["start"]):
                continue
            data = row.to_dict()
            data.update(
                {
                    "epoch_id": f"{row['recording_id']}_{row['task_id']}_PseudoPre_{i:03d}",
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

    # Recompute wPLI features for the pseudo windows, then apply the saved
    # primary baseline to produce PFCI_v2 values.
    pseudo_feat = compute_rows_from_epochs(pseudo_epochs, {"alpha": BAND_DEFS["alpha"], "low_beta": BAND_DEFS["low_beta"]})
    pseudo_feat = pfci_from_baseline(pseudo_feat, baseline)

    # Compare pseudo-onset windows against NW using one recording-level
    # difference per recording, matching the primary paired-test structure.
    combo = pd.concat(
        [main[(main["state"] == "NW") & (main["recording_id"].astype(str).isin(eligible_recordings))], pseudo_feat],
        ignore_index=True,
    )
    pseudo_rec = recording_diffs(combo, "PseudoPre")
    real_rec = recording_diffs(main[main["recording_id"].astype(str).isin(eligible_recordings)], "PreLate")

    # Report both the pseudo-onset effect itself and whether the true PreLate
    # effect is larger than the pseudo-onset effect.
    rows_stats = [paired_stats_from_diffs(pseudo_rec["diff"].to_numpy(float), "Pseudo-onset -2 to 0 s vs NW", "pseudo")]
    joined = real_rec[["recording_id", "diff"]].rename(columns={"diff": "real_diff"}).merge(
        pseudo_rec[["recording_id", "diff"]].rename(columns={"diff": "pseudo_diff"}), on="recording_id", how="inner"
    )
    joined["real_minus_pseudo"] = joined["real_diff"] - joined["pseudo_diff"]
    rows_stats.append(
        paired_stats_from_diffs(
            joined["real_minus_pseudo"].to_numpy(float),
            "Real PreLate effect minus pseudo-onset effect",
            "pseudo",
        )
    )
    joined.to_csv(v2_results / "source_data" / "pfci_v2_pseudo_onset_recording_contrast.csv", index=False)
    stats = adjust(pd.DataFrame(rows_stats))
    return pseudo_feat, stats


def make_sliding(raw_results: Path, v2_results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = pd.read_csv(v2_results / "features" / "pfci_v2_nw_baseline_parameters_cap10.csv")
    events = pd.read_csv(raw_results / "events" / "fog_events_from_raw.csv")
    manifest = pd.read_csv(raw_results / "audit" / "task_file_manifest.csv")
    events = events.merge(manifest[["recording_id", "subject_id", "task_id", "path"]], on=["recording_id", "subject_id", "task_id"], how="left")
    starts = np.arange(-8, 4, 1)
    rows = []
    for _, ev in events.iterrows():
        path = Path(ev["path"])
        # Read only label for validity checks.
        task_df, _ = core.load_task(path)
        labels = task_df["label"].to_numpy(int)
        onset = int(ev["onset_sample"])
        for w0 in starts:
            w1 = w0 + 2
            start = onset + int(w0 * FS)
            end = onset + int(w1 * FS)
            if start < 0 or end > len(labels) or end <= start:
                continue
            seglab = labels[start:end]
            if w1 <= 0 and np.any(seglab != 0):
                continue
            rows.append(
                {
                    "epoch_id": f"{ev['event_id']}_slide_{w0:+.0f}_{w1:+.0f}",
                    "recording_id": ev["recording_id"],
                    "subject_id": ev["subject_id"],
                    "task_id": ev["task_id"],
                    "event_id": ev["event_id"],
                    "state": f"slide_{w0:+.0f}_{w1:+.0f}",
                    "window_start_sec": float(w0),
                    "window_end_sec": float(w1),
                    "window_mid_sec": float((w0 + w1) / 2),
                    "start": int(start),
                    "end": int(end),
                    "start_sample": int(start),
                    "end_sample": int(end),
                    "duration_sec": float((end - start) / FS),
                    "path": str(path),
                    "file_path": str(path),
                }
            )
    slide_epochs = pd.DataFrame(rows)
    slide_feat = compute_rows_from_epochs(slide_epochs, {"alpha": BAND_DEFS["alpha"], "low_beta": BAND_DEFS["low_beta"]})
    slide_feat = pfci_from_baseline(slide_feat, baseline)
    nw = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_cap10.csv")
    nw_mean = nw[nw["state"] == "NW"].groupby("recording_id")["PFCI_v2"].mean()
    stat_rows = []
    rec_rows = []
    for (w0, w1, mid), group in slide_feat.groupby(["window_start_sec", "window_end_sec", "window_mid_sec"]):
        rec_mean = group.groupby("recording_id")["PFCI_v2"].mean()
        common = rec_mean.index.intersection(nw_mean.index)
        diffs = (rec_mean.loc[common] - nw_mean.loc[common]).to_numpy(float)
        row = paired_stats_from_diffs(diffs, f"{w0:.0f} to {w1:.0f} s", "sliding")
        row.update({"window_start_sec": w0, "window_end_sec": w1, "window_mid_sec": mid})
        stat_rows.append(row)
        for rec in common:
            rec_rows.append(
                {
                    "recording_id": rec,
                    "window_start_sec": w0,
                    "window_end_sec": w1,
                    "window_mid_sec": mid,
                    "PFCI_v2": rec_mean.loc[rec],
                    "NW_mean": nw_mean.loc[rec],
                    "diff": rec_mean.loc[rec] - nw_mean.loc[rec],
                }
            )
    stats = adjust(pd.DataFrame(stat_rows)).sort_values("window_mid_sec")
    return slide_feat, stats, pd.DataFrame(rec_rows)


def mixed_effects(v2_results: Path) -> pd.DataFrame:
    data = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_cap10.csv")
    data = data[data["state"].isin(["NW", "PreLate"])].copy()
    data["state_binary"] = (data["state"] == "PreLate").astype(int)
    rows = []
    try:
        import statsmodels.formula.api as smf

        # This MixedLM is a supplementary epoch-level corroboration. With only a
        # small number of recordings, the random-intercept variance may estimate
        # near zero, producing singular-covariance warnings from statsmodels.
        model = smf.mixedlm("PFCI_v2 ~ state_binary", data, groups=data["recording_id"])
        fit = model.fit(reml=False, method="lbfgs", maxiter=500, disp=False)
        rows.append(
            {
                "model": "MixedLM random intercept by recording",
                "estimate": float(fit.params["state_binary"]),
                "se": float(fit.bse["state_binary"]),
                "p_value": float(fit.pvalues["state_binary"]),
                "n_epochs": int(len(data)),
                "n_recordings": int(data["recording_id"].nunique()),
                "converged": bool(getattr(fit, "converged", True)),
            }
        )
    except Exception as exc:
        rows.append(
            {
                "model": "MixedLM random intercept by recording",
                "estimate": np.nan,
                "se": np.nan,
                "p_value": np.nan,
                "n_epochs": int(len(data)),
                "n_recordings": int(data["recording_id"].nunique()),
                "converged": False,
                "error": str(exc),
            }
        )
    rec = recording_diffs(data, "PreLate")
    diffs = rec["diff"].to_numpy(float)
    ci = bootstrap_ci(diffs)
    # This recording-level paired summary is the stable companion analysis when
    # the MixedLM random-effects estimate is on the boundary.
    rows.append(
        {
            "model": "Recording-cluster mean difference",
            "estimate": float(np.mean(diffs)),
            "se": float(np.std(diffs, ddof=1) / np.sqrt(len(diffs))),
            "p_value": float(wilcoxon(diffs, alternative="greater").pvalue),
            "ci_low": ci[0],
            "ci_high": ci[1],
            "n_epochs": int(len(data)),
            "n_recordings": int(len(diffs)),
            "converged": True,
        }
    )
    return pd.DataFrame(rows)


def component_ablation(v2_results: Path) -> pd.DataFrame:
    data = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_cap10.csv")
    rows = []
    score_defs = {"Full PFCI v2": [f"z_{c}" for c in PFCI_COMPONENTS]}
    for c in PFCI_COMPONENTS:
        score_defs[f"leave out {c}"] = [f"z_{x}" for x in PFCI_COMPONENTS if x != c]
    score_defs["alpha-only"] = ["z_alpha_frontal_frontocentral", "z_alpha_parieto_occipital"]
    score_defs["low-beta-only"] = [
        "z_low_beta_global",
        "z_low_beta_frontal_frontocentral",
        "z_low_beta_frontocentral_motor",
    ]
    score_defs["low-beta-global-only"] = ["z_low_beta_global"]
    for label, cols in score_defs.items():
        tmp = data.copy()
        tmp["score"] = tmp[cols].mean(axis=1)
        diffs = recording_diffs(tmp, "PreLate", "score")["diff"].to_numpy(float)
        rows.append(paired_stats_from_diffs(diffs, label, "component_ablation"))
    return adjust(pd.DataFrame(rows))


def band_network_specificity(raw_results: Path, v2_results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_cap10.csv")
    epoch_cols = [c for c in ["epoch_id", "recording_id", "subject_id", "task_id", "event_id", "state", "start", "end", "duration_sec", "path", "file_path"] if c in base.columns]
    epochs = base[epoch_cols].copy()
    feat = compute_rows_from_epochs(
        epochs,
        {"theta": BAND_DEFS["theta"], "alpha": BAND_DEFS["alpha"], "low_beta": BAND_DEFS["low_beta"]},
        low_band="low_beta",
    )
    control_components = [
        "theta_global",
        "theta_frontal_frontocentral",
        "theta_frontocentral_motor",
        "alpha_frontocentral_motor_control",
        "low_beta_parieto_occipital_control",
    ]
    rows = []
    for comp in control_components:
        tmp = feat[["recording_id", "state", comp]].copy()
        tmp["z"] = np.nan
        for rec, idx in tmp.groupby("recording_id").groups.items():
            nw = tmp.loc[idx][tmp.loc[idx, "state"] == "NW"][comp]
            med = nw.median()
            mad = (nw - med).abs().median() * 1.4826
            sd = nw.std(ddof=1)
            scale = mad if np.isfinite(mad) and mad > 1e-6 else sd
            if not np.isfinite(scale) or scale < 1e-6:
                scale = 1.0
            tmp.loc[idx, "z"] = ((tmp.loc[idx, comp] - med) / scale).clip(-5, 5)
        diffs = recording_diffs(tmp, "PreLate", "z")["diff"].to_numpy(float)
        rows.append(paired_stats_from_diffs(diffs, comp, "network_specificity"))
    stats = adjust(pd.DataFrame(rows))
    return feat, stats


def low_beta_sensitivity(v2_results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_epochs = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_all_available.csv")
    rows = all_epochs[all_epochs["state"].isin(["NW", "PreLate"])].copy()
    epoch_cols = [c for c in ["epoch_id", "recording_id", "subject_id", "task_id", "event_id", "state", "start", "end", "duration_sec", "path", "file_path"] if c in rows.columns]
    epochs = rows[epoch_cols].copy()
    outputs = []
    stat_rows = []
    for low_band, label in [("low_beta", "13-30 Hz low-beta (primary)"), ("low_beta_13_20", "13-20 Hz low-beta"), ("beta_20_30", "20-30 Hz beta")]:
        bands = {"alpha": BAND_DEFS["alpha"], low_band: BAND_DEFS[low_band]}
        feat = compute_rows_from_epochs(epochs, bands, low_band=low_band)
        scored = v2.add_pfci_v2(feat, 5.0)
        scored.attrs = {}
        cap = capdf(scored, ["NW", "PreLate"], 10)
        diffs = recording_diffs(cap, "PreLate", "PFCI_v2")["diff"].to_numpy(float)
        row = paired_stats_from_diffs(diffs, label, "band_sensitivity")
        row["low_band"] = low_band
        stat_rows.append(row)
        scored["low_band"] = low_band
        outputs.append(scored)
    return pd.concat(outputs, ignore_index=True), adjust(pd.DataFrame(stat_rows))


def artifact_matching(v2_results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_all_available.csv")
    data = data[data["state"].isin(["NW", "PreLate"])].dropna(subset=["emg_rms", "acc_rms", "PFCI_v2"]).copy()
    matched_rows = []
    balance_rows = []
    for rec, group in data.groupby("recording_id"):
        nw = group[group["state"] == "NW"].sort_values(["task_id", "start"]).copy()
        pre = group[group["state"] == "PreLate"].sort_values(["task_id", "start"]).copy()
        if nw.empty or pre.empty:
            continue
        # Centered cap before matching for computational balance.
        if len(nw) > 20:
            nw = nw.iloc[(len(nw) - 20) // 2 : (len(nw) - 20) // 2 + 20]
        if len(pre) > 20:
            pre = pre.iloc[(len(pre) - 20) // 2 : (len(pre) - 20) // 2 + 20]
        used_nw = set()
        for _, prow in pre.iterrows():
            available = nw.loc[~nw.index.isin(used_nw)]
            if available.empty:
                break
            px = np.array([np.log1p(prow["emg_rms"]), np.log1p(prow["acc_rms"])])
            ax = np.column_stack([np.log1p(available["emg_rms"].to_numpy(float)), np.log1p(available["acc_rms"].to_numpy(float))])
            dist = np.linalg.norm(ax - px, axis=1)
            match_idx = available.index[int(np.argmin(dist))]
            used_nw.add(match_idx)
            matched_rows.append(prow.to_dict() | {"match_pair": f"{rec}_{len(used_nw):03d}"})
            matched_rows.append(nw.loc[match_idx].to_dict() | {"match_pair": f"{rec}_{len(used_nw):03d}"})
        rec_matched = pd.DataFrame([r for r in matched_rows if r["recording_id"] == rec])
        if not rec_matched.empty:
            for metric in ["emg_rms", "acc_rms"]:
                before = group.groupby("state")[metric].mean()
                after = rec_matched.groupby("state")[metric].mean()
                balance_rows.append(
                    {
                        "recording_id": rec,
                        "metric": metric,
                        "before_diff": float(before.get("PreLate", np.nan) - before.get("NW", np.nan)),
                        "after_diff": float(after.get("PreLate", np.nan) - after.get("NW", np.nan)),
                    }
                )
    matched = pd.DataFrame(matched_rows)
    diffs = recording_diffs(matched, "PreLate", "PFCI_v2")["diff"].to_numpy(float)
    stats = adjust(pd.DataFrame([paired_stats_from_diffs(diffs, "Artifact-matched PreLate vs NW", "artifact_matching")]))
    balance = pd.DataFrame(balance_rows)
    return matched, stats, balance


def peripheral_control_columns(recording_id: str, n_columns: int) -> dict[str, int | None]:
    offset = 0 if n_columns == 61 else -1
    rec = str(recording_id)
    ecg_readme = 31 if rec == "009" else 30
    io_readme = 29 if rec == "001" else None
    return {
        "ecg_col": ecg_readme + offset,
        "io_col": None if io_readme is None else io_readme + offset,
    }


def add_ecg_io_metrics(v2_results: Path) -> pd.DataFrame:
    data = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_all_available.csv")
    data["ecg_rms"] = np.nan
    data["io_rms"] = np.nan
    for path, idx in data.groupby("path").groups.items():
        rec = str(data.loc[list(idx), "recording_id"].iloc[0])
        spec = core.detect_cols(Path(path))
        cols = peripheral_control_columns(rec, spec["n_columns"])
        usecols = [cols["ecg_col"]]
        names = ["ecg"]
        if cols["io_col"] is not None:
            usecols.append(cols["io_col"])
            names.append("io")
        raw = pd.read_csv(path, header=None, usecols=usecols, names=names, low_memory=False).apply(pd.to_numeric, errors="coerce")
        raw = raw.interpolate(limit_direction="both")
        for row_idx in idx:
            start = int(data.at[row_idx, "start"])
            end = int(data.at[row_idx, "end"])
            data.at[row_idx, "ecg_rms"] = float(np.sqrt(np.nanmean(raw.iloc[start:end]["ecg"].to_numpy(float) ** 2)))
            if "io" in raw.columns:
                data.at[row_idx, "io_rms"] = float(np.sqrt(np.nanmean(raw.iloc[start:end]["io"].to_numpy(float) ** 2)))
    return data


def ecg_io_stats(data: pd.DataFrame) -> pd.DataFrame:
    base = data[data["state"].isin(["NW", "PreLate"])].copy()
    rows = []
    # ECG high-exclusion and residualization.
    parts = []
    for _, rec_df in base.groupby("recording_id"):
        thr = rec_df["ecg_rms"].quantile(0.8)
        parts.append(rec_df[rec_df["ecg_rms"] <= thr].copy())
    diffs = recording_diffs(capdf(pd.concat(parts, ignore_index=True), ["NW", "PreLate"], 10), "PreLate", "PFCI_v2")["diff"].to_numpy(float)
    rows.append(paired_stats_from_diffs(diffs, "Remove high ECG", "ecg_io"))

    resid_rows = []
    for _, rec_df in base.dropna(subset=["ecg_rms"]).groupby("recording_id"):
        x = np.column_stack([np.ones(len(rec_df)), np.log1p(rec_df["ecg_rms"].to_numpy(float))])
        y = rec_df["PFCI_v2"].to_numpy(float)
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        tmp = rec_df.copy()
        tmp["PFCI_ecg_resid"] = y - x[:, 1:] @ beta[1:]
        resid_rows.append(tmp)
    resid = pd.concat(resid_rows, ignore_index=True)
    diffs = recording_diffs(capdf(resid, ["NW", "PreLate"], 10), "PreLate", "PFCI_ecg_resid")["diff"].to_numpy(float)
    rows.append(paired_stats_from_diffs(diffs, "Residualized ECG", "ecg_io"))

    # IO is available only for recording 001 per README table; report availability.
    io_available = base.dropna(subset=["io_rms"])
    rows.append(
        {
            "label": "IO/EOG availability",
            "family": "ecg_io",
            "n": int(io_available["recording_id"].nunique()),
            "mean_diff": np.nan,
            "median_diff": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "cohens_dz": np.nan,
            "wilcoxon_p": np.nan,
            "sign_p": np.nan,
            "direction_positive": np.nan,
            "direction_total": np.nan,
            "direction_consistency": "not group-testable",
            "note": "IO/EOG column is available only for subject 001 in the README 27-31 table.",
        }
    )
    return adjust(pd.DataFrame(rows))


def channel_jackknife(v2_results: Path) -> pd.DataFrame:
    base = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_cap10.csv")
    epoch_cols = [c for c in ["epoch_id", "recording_id", "subject_id", "task_id", "event_id", "state", "start", "end", "duration_sec", "path", "file_path"] if c in base.columns]
    epochs = base[epoch_cols].copy()
    sos_by_band = {
        band: butter(4, [lo, hi], btype="bandpass", fs=FS_FEAT, output="sos")
        for band, (lo, hi) in {"alpha": BAND_DEFS["alpha"], "low_beta": BAND_DEFS["low_beta"]}.items()
    }
    feature_rows = []
    for path, group in epochs.groupby("path"):
        df, _ = core.load_task(Path(path))
        eeg = df[EEG_CHANNELS].to_numpy(float)
        for _, er in group.iterrows():
            seg = eeg[int(er["start"]) : int(er["end"]), :][::DS, :]
            filtered_by_band = {}
            for band, sos in sos_by_band.items():
                try:
                    filtered_by_band[band] = sosfiltfilt(sos, seg, axis=0)
                except ValueError:
                    filtered_by_band[band] = np.zeros_like(seg)
            base_row = {k: er[k] for k in er.index if k not in PFCI_COMPONENTS}
            for ch in EEG_CHANNELS:
                roi_an = band_analytic_from_filtered(filtered_by_band, leaveout=ch)
                row = dict(base_row)
                row["dropped_channel"] = ch
                row.update(components_from_roi_an(roi_an, low_band="low_beta"))
                feature_rows.append(row)

    features = pd.DataFrame(feature_rows)
    stats_rows = []
    for ch, feat in features.groupby("dropped_channel"):
        scored = v2.add_pfci_v2(feat.copy(), 5.0)
        scored.attrs = {}
        diffs = recording_diffs(scored, "PreLate", "PFCI_v2")["diff"].to_numpy(float)
        row = paired_stats_from_diffs(diffs, f"drop {ch}", "channel_jackknife")
        row["dropped_channel"] = ch
        stats_rows.append(row)
    features.to_csv(v2_results / "source_data" / "pfci_v2_channel_jackknife_epoch_features.csv", index=False)
    return adjust(pd.DataFrame(stats_rows))


def influence_diagnostics(v2_results: Path, raw_results: Path) -> pd.DataFrame:
    data = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_cap10.csv")
    audit = pd.read_csv(raw_results / "audit" / "recording_audit.csv")
    high_fog = audit.sort_values("fog_ratio", ascending=False).iloc[0]["recording_id"]
    low_event = audit[audit["n_fog_events"] > 0].sort_values("n_fog_events").iloc[0]["recording_id"]
    exclusions = {
        "exclude highest FoG ratio": [high_fog],
        "exclude lowest event recording": [low_event],
        "exclude recording 003": ["003"],
        "exclude 008-1": ["008-1"],
        "exclude 008-2": ["008-2"],
        "exclude both 008 recordings": ["008-1", "008-2"],
    }
    rows = []
    for label, recs in exclusions.items():
        kept = data[~data["recording_id"].astype(str).isin([str(r) for r in recs])]
        diffs = recording_diffs(kept, "PreLate", "PFCI_v2")["diff"].to_numpy(float)
        row = paired_stats_from_diffs(diffs, label, "influence")
        row["excluded_recordings"] = ",".join(map(str, recs))
        rows.append(row)
    return adjust(pd.DataFrame(rows))


def split_half_reliability(v2_results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = pd.read_csv(v2_results / "features" / "pfci_v2_epoch_roi_all_available.csv")
    data = data[data["state"].isin(["NW", "PreLate"])].sort_values(["recording_id", "state", "task_id", "start"]).copy()
    rows = []
    for rec, group in data.groupby("recording_id"):
        diffs = {}
        for half_name, parity in [("odd", 0), ("even", 1)]:
            parts = []
            for state, st_df in group.groupby("state"):
                st_df = st_df.reset_index(drop=True)
                parts.append(st_df.iloc[np.arange(len(st_df)) % 2 == parity])
            half = pd.concat(parts, ignore_index=True)
            recdiff = recording_diffs(half, "PreLate", "PFCI_v2")
            if not recdiff.empty:
                diffs[half_name] = float(recdiff["diff"].iloc[0])
        if "odd" in diffs and "even" in diffs:
            rows.append({"recording_id": rec, "odd_diff": diffs["odd"], "even_diff": diffs["even"]})
    split = pd.DataFrame(rows)
    if len(split) >= 3:
        pear = pearsonr(split["odd_diff"], split["even_diff"])
        spear = spearmanr(split["odd_diff"], split["even_diff"])
        same_sign = int(np.sum((split["odd_diff"] > 0) & (split["even_diff"] > 0)))
    else:
        pear = (np.nan, np.nan)
        spear = (np.nan, np.nan)
        same_sign = 0
    stats = pd.DataFrame(
        [
            {
                "metric": "split-half recording effect",
                "n_recordings": int(len(split)),
                "pearson_r": float(pear.statistic) if hasattr(pear, "statistic") else float(pear[0]),
                "pearson_p": float(pear.pvalue) if hasattr(pear, "pvalue") else float(pear[1]),
                "spearman_r": float(spear.statistic) if hasattr(spear, "statistic") else float(spear[0]),
                "spearman_p": float(spear.pvalue) if hasattr(spear, "pvalue") else float(spear[1]),
                "same_positive_direction": same_sign,
                "direction_total": int(len(split)),
            }
        ]
    )
    return split, stats
