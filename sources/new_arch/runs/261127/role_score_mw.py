"""Replot the fixed IEEE39 fault16 + power35 experiment in signed MW."""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ARCH = Path(__file__).resolve().parents[2]
CASE = "fault16_power35_delayed"
TRACE = ARCH / "results/261120/fast_om_ieee39_mappo/role_scene_batch_v2" / CASE / "fixed"
OUT = ARCH / "results/261127/role_score_mw" / CASE
sys.path[:0] = [str(ARCH / "runs/261120/fast_om_ieee39_mappo"),
                str(ARCH / "runs/261126/role_score"),
                str(ARCH.parents[1] / "packages/fast-om")]

from contribution_score import relative_angle, signed_extremum, system_need
from role_scene_sweep import StudyBackend
from vsg_bench.controllers import FixedController
from vsg_bench.specs import ScenarioSpec


def main():
    with np.load(TRACE / "signals.npz") as stored:
        data = dict(stored)
    time, power = data["time"], data["power"]
    online = data["active_agents"]
    if "apparent" in data:
        apparent_mva = data["apparent"] / 1e6
    else:
        # Recover terminal voltage using the same backend and verify replay alignment.
        backend = StudyBackend(ScenarioSpec.read(TRACE / "scenario.json"), None)
        signals = backend.reset()
        params = FixedController().parameters(backend.baseline, 1)
        voltage = []
        for k in range(len(time)):
            for key in ("time", "power", "source_current_rms_a"):
                np.testing.assert_allclose(signals[key][0], data[key][k], rtol=1e-7, atol=1e-5)
            voltage.append(signals["source_voltage"][0])
            if k + 1 < len(time):
                signals = backend.advance(params)
        apparent_mva = np.sqrt(3) * np.asarray(voltage) * data["source_current_rms_a"] / 1e6
    capacity = np.max(np.where(online, apparent_mva, 0), axis=0)
    if not np.all(np.isfinite(capacity) & (capacity > 0)):
        raise ValueError("Invalid per-unit apparent-power peaks")
    base = (time >= 9) & (time < 10)
    dp_mw = (power - power[base].mean(axis=0)) / 1e6
    angle = relative_angle(data["theta"], online)
    angle = np.rad2deg(angle - angle[base].mean(axis=0))
    need, need_source = system_need(data, dp_mw, 60.)
    ends = np.arange(10.2, time[-1] + 1e-9, .1)
    windows = [(time > end - .2) & (time <= end) for end in ends]
    x = np.array([dp_mw[idx].mean(axis=0) for idx in windows])
    y = np.array([[signed_extremum(col) for col in angle[idx].T] for idx in windows])
    p_support = np.array([(dp_mw[idx] * need[idx, None]).mean(axis=0) for idx in windows]) / capacity
    score = np.tanh((.6 * p_support / max(p_support.std(), 1e-6) +
                     .4 * y / max(y.std(), 1e-3)) / 2)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "scores.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["window_end_s", "unit", "delta_mw", "angle_signed_deg",
                         "capacity_proxy_mva", "power_support", "score", "h", "h_known", "role"])
        for j, end in enumerate(ends):
            for i in range(power.shape[1]):
                writer.writerow([round(end, 4), i + 1, x[j, i], y[j, i], capacity[i],
                                 p_support[j, i], score[j, i], float("nan"), False, ""])
    (OUT / "summary.json").write_text(json.dumps({
        "case": CASE, "windows": len(ends), "units": power.shape[1],
        "capacity_proxy_mva": capacity.tolist(), "need_source": need_source,
        "classified_points": 0, "h_known": False,
        "capacity_proxy": "maximum observed terminal apparent power, not a verified rating",
    }, indent=2))

    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(13, 5.4), layout="constrained")
    for panel in (ax, zoom):
        panel.axhline(0, lw=.7, color="#919aa4")
        panel.axvline(0, lw=.7, color="#919aa4")
        panel.grid(color="#e5e7eb", lw=.6)
        panel.set_axisbelow(True)
        panel.set_xlabel("Signed active power deviation (MW)")
    ax.set_ylabel("Signed relative angle excursion (deg)")
    for i, color in enumerate(plt.get_cmap("tab10").colors):
        for panel in (ax, zoom):
            panel.plot(x[:, i], y[:, i], lw=.65, alpha=.35, color=color)
            panel.scatter(x[:, i], y[:, i], s=12, alpha=.8, color=color, label=f"U{i+1}")
    ax.set_title("Full sampled range")
    zoom.set_title("Central region")
    zoom.set_xlim(-85, 55)
    zoom.set_ylim(-9, 6)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=10, frameon=False)
    fig.suptitle("IEEE39 · bus 16 fault + delayed bus 35 power reduction")
    fig.savefig(OUT / "trajectories_mw.png", dpi=180)


if __name__ == "__main__":
    main()
