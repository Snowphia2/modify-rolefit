#!/usr/bin/env python3
"""Plot ten VSG frequency traces from completed native fault scans.

These figures describe the OpenModelica candidate, without MATLAB/SPS parity.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/fault_cct_native"


def load_case(case_dir: Path) -> tuple[dict, np.ndarray, np.ndarray, list[str]]:
    run = json.loads((case_dir / "run.json").read_text())
    if run.get("status") != "completed":
        raise ValueError(f"{case_dir.name}: status is {run.get('status')}")
    frame = pd.read_csv(case_dir / "trajectory.csv")
    controls = json.loads((ROOT / "build/network_F0_20_final_v2/source_snapshot/controls.json").read_text())
    machines = sorted(controls["machines"], key=lambda machine: machine["index"])
    columns = [f"control_{machine['sid']}.omega" for machine in machines]
    if len(columns) != 10 or any(column not in frame for column in columns):
        raise ValueError(f"{case_dir.name}: expected ten source-ordered omega columns")
    frame = frame.drop_duplicates(subset="time", keep="last")
    times = frame["time"].to_numpy(dtype=float)
    frequencies = frame[columns].to_numpy(dtype=float) / (2 * math.pi)
    if (len(times) < 2 or abs(times[0]) > 1e-8
            or abs(times[-1] - float(run["stop_s"])) > 1e-7
            or np.any(np.diff(times) <= 0)
            or not np.isfinite(frequencies).all()):
        raise ValueError(f"{case_dir.name}: incomplete or invalid trajectory")
    return run, times, frequencies, [f"DG{machine['index']}" for machine in machines]


def draw(case_dir: Path, output_dir: Path) -> list[Path]:
    run, times, frequencies, machine_labels = load_case(case_dir)
    fault_on = float(run["fault_on_s"])
    off_command = float(run["fault_off_command_s"])
    actual_open = [float(value) for value in run["actual_open_time_s"].values()]
    last_open = max(actual_open)
    if not all(math.isfinite(value) for value in actual_open):
        raise ValueError(f"{case_dir.name}: invalid contact opening times")

    duration = float(run["fault_duration_command_s"])
    windows = [("full", (0.0, 20.0)), ("onset_10_12s", (10.0, 12.0))]
    if off_command > 12:
        windows.append(("clearing", (max(10.0, off_command - 0.5), min(20.0, last_open + 1.5))))
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    colors = plt.get_cmap("tab10").colors
    for suffix, (start, end) in windows:
        selected = (times >= start) & (times <= end)
        fig, ax = plt.subplots(figsize=(13, 6.5))
        fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.16)
        for index, label in enumerate(machine_labels):
            ax.plot(times[selected], frequencies[selected, index], color=colors[index],
                    lw=1.0, alpha=0.8, label=label, rasterized=True)
        ax.plot(times[selected], frequencies[selected].mean(axis=1), color="black",
                lw=2.0, label="Ten-machine mean")
        ax.axhline(60.0, color="0.45", ls=":", lw=1.1, label="60 Hz reference")
        if start <= fault_on <= end:
            ax.axvline(fault_on, color="#c03a2b", ls="--", lw=1.5,
                       label=f"Fault on command: {fault_on:g} s")
        if start <= off_command <= end:
            ax.axvline(off_command, color="#cc7a00", ls="--", lw=1.5,
                       label=f"Clear command: {off_command:g} s")
        if start <= last_open <= end:
            ax.axvspan(min(actual_open), last_open, color="#777777", alpha=0.14,
                       label="Three actual contact openings")
            ax.axvline(last_open, color="#555555", ls="-.", lw=1.5,
                       label=f"Last actual opening: {last_open:.4f} s")
        ax.set_xlim(start, end)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("VSG frequency (Hz) = control_*.omega / (2π)")
        ax.set_title(f"OpenModelica VSG39 candidate | commanded fault duration {duration:g} s")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8, ncol=2, framealpha=0.9)
        fig.text(0.5, 0.035, "Native OpenModelica candidate; MATLAB/SPS trajectory parity not verified.",
                 ha="center", fontsize=9, color="0.35")
        path = output_dir / f"{case_dir.name}_{suffix}.png"
        fig.savefig(path, dpi=170)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=["d_0p700", "d_1p000", "d_3p000", "d_5p000"],
                        help="Case directory names under fault_cct_native")
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "plots")
    args = parser.parse_args()
    for case in args.cases:
        try:
            for path in draw(RESULTS / case, args.output_dir):
                print(path)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            print(f"Skipped {case}: {exc}")


if __name__ == "__main__":
    main()
