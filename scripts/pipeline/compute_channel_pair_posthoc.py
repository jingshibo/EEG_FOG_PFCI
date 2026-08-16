#!/usr/bin/env python3
"""Post-hoc channel-pair wPLI validation from raw task files and epoch CSV."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("pfci_core", SCRIPT_DIR / "run_pfci_end_to_end_fast.py")
core = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(core)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--cap", type=int, default=10)
    parser.add_argument("--seed", type=int, default=core.SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.results)
    epochs = pd.read_csv(out / "epochs" / "epoch_index_from_raw.csv")
    selected = core.capdf(epochs[epochs["state"].isin(["NW", "PreLate"])], ["NW", "PreLate"], args.cap, args.seed)
    rows = []
    groups = list(selected.groupby("path"))
    print(f"channel-pair selected epochs {len(selected)} tasks {len(groups)}", flush=True)

    for i, (path, group) in enumerate(groups, 1):
        print(f"  channel-pair task {i}/{len(groups)} {Path(path).name} epochs={len(group)}", flush=True)
        df, _ = core.load_task(Path(path))
        eeg = df[core.EEG_CHANNELS].to_numpy(float)
        for _, er in group.iterrows():
            seg_eeg = eeg[int(er.start) : int(er.end), :]
            ch_an, roi_an = core.band_analytic(seg_eeg)
            feat_end = ch_an["low_beta"].shape[0]
            base = {
                key: er[key]
                for key in [
                    "epoch_id",
                    "recording_id",
                    "subject_id",
                    "task_id",
                    "event_id",
                    "state",
                    "start_sample",
                    "end_sample",
                    "start",
                    "end",
                    "duration_sec",
                    "valid",
                    "file_path",
                    "path",
                ]
            }
            rows.append(
                {
                    **base,
                    "emg_rms": np.nan,
                    "acc_rms": np.nan,
                    **core.comps_from_analytic(ch_an, roi_an, 0, feat_end, "channel_pair"),
                }
            )

    cp = core.add_pfci(pd.DataFrame(rows))
    cp.to_csv(out / "features" / "pfci_epoch_channel_pair_cap10.csv", index=False)

    main_roi = pd.read_csv(out / "features" / "pfci_epoch_main_roi_average_cap10.csv")
    stats = pd.DataFrame(
        [
            core.paired(main_roi, "PFCI", "PreLate", "Main ROI-average"),
            core.paired(cp, "PFCI", "PreLate", "Channel-pair"),
        ]
    )
    stats = core.adjust(stats)
    stats.to_csv(out / "statistics" / "pfci_main_and_channel_pair_stats.csv", index=False)
    stats.query("label == 'Main ROI-average'").to_csv(out / "statistics" / "pfci_main_stats.csv", index=False)

    with open(out / "logs" / "channel_pair_posthoc_note.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "cap_per_recording_state": args.cap,
                "seed": args.seed,
                "source": "raw task files plus epoch_index_from_raw.csv",
                "method": "mean wPLI over all channel pairs for each ROI pair before PFCI construction",
            },
            fh,
            indent=2,
        )

    core.figures(out)
    core.write_results_readme(out)
    print(f"done channel-pair posthoc {out}", flush=True)


if __name__ == "__main__":
    main()
