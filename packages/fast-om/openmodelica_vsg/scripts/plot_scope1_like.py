#!/usr/bin/env python3
"""Draw Scope1-like frequency plots for completed OpenModelica fault cases."""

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
CONTROLS = ROOT / "data/extracted/controls.json"
CASES = ("d_0p700", "d_1p000", "d_3p000", "d_5p000")
COLORS = (
    "#f4d35e", "#42c6e3", "#f28482", "#a3e635", "#c4a7e7",
    "#ff9f43", "#83d0c9", "#f7a8d8", "#b8c0ff", "#ffffff",
)


def load_case(case: str) -> tuple[dict, np.ndarray, np.ndarray, list[str]]:
    case_dir = RESULTS / case
    run = json.loads((case_dir / "run.json").read_text())
    if run.get("status") != "completed":
        raise ValueError(f"{case}: case is not completed")

    controls = json.loads(CONTROLS.read_text())
    machines = sorted(controls["machines"], key=lambda item: item["index"])
    indices = [machine["index"] for machine in machines]
    if indices != list(range(1, 11)):
        raise ValueError("controls.json does not contain DG1 through DG10")
    columns = [f"control_{machine['sid']}.omega" for machine in machines]
    frame = pd.read_csv(case_dir / "trajectory.csv", usecols=["time", *columns])
    frame = frame.drop_duplicates(subset="time", keep="last")
    time = frame["time"].to_numpy(dtype=float)
    frequency_pu = frame[columns].to_numpy(dtype=float) / (2 * math.pi * 60)
    stop = float(run["stop_s"])
    if (len(time) < 2 or not np.isfinite(time).all()
            or not np.isfinite(frequency_pu).all()
            or abs(time[0]) > 1e-8 or abs(time[-1] - stop) > 1e-7
            or np.any(np.diff(time) <= 0)):
        raise ValueError(f"{case}: invalid or incomplete trajectory")
    return run, time, frequency_pu, [f"DG{index}" for index in indices]


def plot_case(case: str, output_dir: Path, window: tuple[float, float] | None = None) -> Path:
    run, time, frequency_pu, labels = load_case(case)
    start, end = window if window is not None else (0.0, float(run["stop_s"]))
    selected = (time >= start) & (time <= end)
    if selected.sum() < 2:
        raise ValueError(f"{case}: fewer than two samples in plot window")
    visible = frequency_pu[selected]

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": "#e6edf3", "axes.labelcolor": "#e6edf3",
        "xtick.color": "#cbd5e1", "ytick.color": "#cbd5e1",
    })
    fig, ax = plt.subplots(figsize=(15, 7.5), facecolor="#11151b")
    ax.set_facecolor("#080b10")
    for i, label in enumerate(labels):
        ax.plot(time[selected], visible[:, i], color=COLORS[i], lw=1.0,
                alpha=0.95, label=label, rasterized=True)

    fault_on = float(run["fault_on_s"])
    fault_off = float(run["fault_off_command_s"])
    if start <= fault_on <= end:
        ax.axvline(fault_on, color="#f87171", ls="--", lw=1.4,
                   label=f"Fault command {fault_on:g} s")
    if start <= fault_off <= end:
        ax.axvline(fault_off, color="#fb923c", ls="--", lw=1.4,
                   label=f"Clear command {fault_off:g} s")

    low, high = float(visible.min()), float(visible.max())
    padding = max((high - low) * 0.09, 0.00025)
    ax.set_ylim(low - padding, high + padding)
    ax.set_xlim(start, end)
    ax.set_xlabel("Time (s)", labelpad=8)
    ax.set_ylabel("Frequency (pu)", labelpad=9)
    ax.grid(color="#34404e", alpha=0.58, lw=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#657182")

    duration = float(run["fault_duration_command_s"])
    title = (f"OpenModelica candidate | Scope1-like DG frequency | "
             f"fault duration {duration:g} s")
    fig.suptitle(title, x=0.055, y=0.97, ha="left", fontsize=15, color="#f1f5f9")
    fig.text(0.055, 0.925,
             "DG1–DG10 follow controls.json index order; frequency = omega / (2π × 60).",
             ha="left", color="#aab8c8", fontsize=10)
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.065),
               ncol=6, frameon=False, fontsize=9, labelcolor="#e6edf3",
               handlelength=2.2, columnspacing=1.7)
    fig.text(0.5, 0.022,
             "OpenModelica candidate trajectory; no measured Simulink Scope1 data are shown.",
             ha="center", color="#aab8c8", fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.875, bottom=0.23)

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "full" if window is None else "clear_zoom"
    output = output_dir / f"scope1_like_{case}_{suffix}.png"
    fig.savefig(output, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS / "plots")
    args = parser.parse_args()
    for case in CASES:
        print(plot_case(case, args.output_dir))
    print(plot_case("d_5p000", args.output_dir, window=(14.5, 16.5)))


if __name__ == "__main__":
    main()
