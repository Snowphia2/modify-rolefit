"""汇总 IEEE39 冻结评估的频率、母线电压、相角和控制动作。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

METHODS = {
    "fixed": "Fixed 1× M/D",
    "fixed_max": "Fixed 4× M/D",
    "mappo_tracking": "Tracking",
    "mappo_frequency_recovery": "Recovery",
    "mappo_frequency_recovery_rocof": "Recovery + RoCoF",
}
CASES = {
    "normal": "Normal",
    "bus31_50ms": "Bus 31 fault, 50 ms",
    "bus31_120ms": "Bus 31 fault, 120 ms",
    "bus16_50ms": "Bus 16 fault, 50 ms",
    "source35_up": "Bus 35 power +80 MW",
    "source35_down": "Bus 35 power -80 MW",
}
COLORS = ("#535760", "#8b678a", "#2878b4", "#267a56", "#bf6732")


def analyze(root: Path) -> tuple[dict, dict]:
    result = json.loads((root / "result.json").read_text())
    with np.load(root / "signals.npz") as archive:
        time, frequency, voltage, theta, md = (
            archive[key] for key in ("time", "frequency", "voltage", "theta", "applied_parameters")
        )
    window = time >= 10.0 - 1e-8
    reference = (time >= 9.0 - 1e-8) & ~window
    voltage_ref = np.median(voltage[reference], axis=0)
    freq_ref = np.median(frequency[reference], axis=0)
    phase_spread = np.rad2deg(np.ptp(theta - theta[np.flatnonzero(reference)[-1]], axis=1))
    voltage_pct = 100 * voltage / voltage_ref
    post_voltage_pct = voltage_pct[window]
    fault_bus = next((event["target"] for event in result["event_log"] if "actual_open_s" in event), None)
    remote_buses = np.arange(1, voltage.shape[1] + 1) != fault_bus
    buses_below_90 = (post_voltage_pct < 90).sum(axis=1)
    bus_sample, bus = np.unravel_index(np.argmin(post_voltage_pct), post_voltage_pct.shape)
    frequency_shock = frequency[window] - freq_ref
    tail = time >= time[-1] - 2.0 - 1e-8
    rocof = {}
    for samples in (2, 10):
        delta = time[samples:] - time[:-samples]
        rate = np.abs(frequency[samples:] - frequency[:-samples]) / delta[:, None]
        rocof[samples] = float(rate[window[samples:]].max())
    mean_abs_error = np.abs(frequency - 60.0).mean(axis=1)
    integral = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    row = {
        "reason": result["reason"],
        "recovered": result["recovered"],
        "survived": result["survived"],
        "end_s": result["end_s"],
        "settled_s": result["settled_time_s"],
        "qualification_start_s": result["start_s"],
        "post10_max_abs_error_hz": float(np.abs(frequency[window] - 60.0).max()),
        "post10_nadir_hz": float(frequency[window].min()),
        "post10_max_node_frequency_drop_hz": float(max(0.0, -frequency_shock.min())),
        "post10_max_node_frequency_rise_hz": float(max(0.0, frequency_shock.max())),
        "post10_mean_machine_iae_hz_s": float(integral(mean_abs_error[window], time[window])),
        "post10_max_frequency_spread_hz": float(np.ptp(frequency[window], axis=1).max()),
        "tail_max_abs_error_hz": float(np.abs(frequency[tail] - 60.0).max()),
        "post10_rocof_20ms_hz_s": rocof[2],
        "post10_rocof_100ms_hz_s": rocof[10],
        "post10_max_phase_displacement_spread_deg": float(phase_spread[window].max()),
        "post10_min_voltage_kv": float(voltage[window].min() / 1e3),
        "post10_worst_local_voltage_dip_pct": float(max(0.0, 100 - voltage_pct[window][bus_sample, bus])),
        "post10_min_nonfault_bus_voltage_pct": float(post_voltage_pct[:, remote_buses].min()),
        "post10_max_buses_below90pct": int(buses_below_90.max()),
        "post10_bus_seconds_below90pct": float(integral(buses_below_90, time[window])),
        "worst_dip_bus": int(bus + 1),
        "worst_dip_time_s": float(time[window][bus_sample]),
        "post10_max_voltage_increase_pct": float(max(0.0, voltage_pct[window].max() - 100)),
        "m_min": float(md[..., 0].min()),
        "m_max": float(md[..., 0].max()),
        "d_min": float(md[..., 1].min()),
        "d_max": float(md[..., 1].max()),
        "checkpoint_sha256": result.get("checkpoint_sha256", ""),
    }
    series = {
        "time": time[window],
        "frequency": np.abs(frequency[window] - 60.0).max(axis=1),
        "voltage": voltage_pct[window].min(axis=1),
        "phase": phase_spread[window],
        "frequency_min": frequency[window].min(axis=1),
        "frequency_max": frequency[window].max(axis=1),
        "voltage_v": voltage[window],
        "voltage_ref_v": voltage_ref,
    }
    return row, series


def render(output: Path, cases: dict) -> None:
    fig, axes_array = plt.subplots(len(cases), 3, figsize=(14, 2.35 * len(cases)), sharex=True, squeeze=False)
    axes: list[list[Axes]] = axes_array.tolist()
    for index, (case, curves) in enumerate(cases.items()):
        for (method, label), color in zip(METHODS.items(), COLORS, strict=True):
            data = curves[method]
            for column, key in enumerate(("frequency", "voltage", "phase")):
                axes[index][column].plot(data["time"], data[key], color=color, label=label, linewidth=1.05)
        axes[index][0].axhline(.05, color="#999999", linestyle=":", linewidth=.8)
        axes[index][0].set_ylabel(CASES[case], fontsize=9)
        for ax in axes[index]:
            ax.grid(alpha=.2)
            ax.set_xlim(10, 20)
    for axis, title in zip(axes[0], ("Worst freq. error (Hz)", "Lowest bus voltage (% of own pre-event)", "Angle displacement spread (deg)"), strict=True):
        axis.set_title(title, fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS), bbox_to_anchor=(0.5, .997))
    fig.tight_layout(rect=(0, 0, 1, .967))
    fig.savefig(output / "grid_response.png", dpi=165)
    plt.close(fig)


def render_operating_envelopes(output: Path, cases: dict) -> None:
    voltage_ref = cases["normal"]["fixed"]["voltage_ref_v"]
    fig, axes_array = plt.subplots(len(cases), 3, figsize=(14, 2.35 * len(cases)), sharex=True, squeeze=False)
    axes: list[list[Axes]] = axes_array.tolist()
    for (case, curves), (frequency_ax, low_ax, high_ax) in zip(cases.items(), axes, strict=True):
        frequency_ax.axhspan(59.95, 60.05, color="#999999", alpha=.12)
        frequency_ax.axhline(60, color="#666666", linestyle=":", linewidth=.8)
        low_ax.axhline(100, color="#666666", linestyle=":", linewidth=.8)
        high_ax.axhline(100, color="#666666", linestyle=":", linewidth=.8)
        for (method, label), color in zip(METHODS.items(), COLORS, strict=True):
            data = curves[method]
            time = data["time"]
            low, high = data["frequency_min"], data["frequency_max"]
            frequency_ax.plot(time, (low + high) / 2, color=color, label=label, linewidth=1.0)
            frequency_ax.fill_between(time, low, high, color=color, alpha=.11, linewidth=0)
            voltage_pct = 100 * data["voltage_v"] / voltage_ref
            low_ax.plot(time, voltage_pct.min(axis=1), color=color, linewidth=1.0)
            high_ax.plot(time, voltage_pct.max(axis=1), color=color, linewidth=1.0)
        frequency_ax.set_ylabel(CASES[case], fontsize=9)
        for ax in (frequency_ax, low_ax, high_ax):
            ax.grid(alpha=.2)
            ax.set_xlim(10, 20)
    titles = ("VSG frequency envelope (Hz)", "Lowest bus voltage (%)", "Highest bus voltage (%)")
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS), bbox_to_anchor=(0.5, .997))
    fig.text(.5, .012, "Voltage reference: per-bus median at 9–10 s in the undisturbed fixed 1× M/D run.", ha="center")
    fig.tight_layout(rect=(0, .023, 1, .967))
    fig.savefig(output / "frequency_voltage_envelopes.png", dpi=165)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    curves = {}
    for case in CASES:
        curves[case] = {}
        for method in METHODS:
            row, series = analyze(args.output / case / method)
            rows.append({"case": case, "method": method, **row})
            curves[case][method] = series
    with (args.output / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    render(args.output, curves)
    render_operating_envelopes(args.output, curves)


if __name__ == "__main__":
    main()
