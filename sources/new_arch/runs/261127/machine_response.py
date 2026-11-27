"""Plot per-source power and signed angle around selected Fast-OM events."""
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARCH = Path(__file__).resolve().parents[2]
RESULTS = ARCH / "results"
OUT = RESULTS / "261127/machine_response"
GRID39 = RESULTS / "261120/fast_om_ieee39_mappo"
WIND = RESULTS / "261125/fast_om_wind39_long/refined"
BUSES39 = ["T→39", 31, 32, 21, 34, 24, 35, 37, 38, 30]


def metadata(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def render(folder, name, buses, onset, baseline, phases, width, stride, power_scale, *, plot_mw=False):
    with np.load(folder / "signals.npz") as signals:
        t = signals["time"]
        power = signals["power"] * power_scale
        active = next((signals[k] for k in ("active", "active_agents") if k in signals),
                      np.ones_like(power, dtype=bool)).astype(bool)
        phase = signals["theta"]
        online_phase = np.where(active, phase, 0.)
        relative = phase - online_phase.sum(axis=1, keepdims=True) / np.maximum(1, active.sum(axis=1, keepdims=True))
    base = (t >= onset - baseline - 1e-8) & (t < onset - 1e-8)
    dp = power - power[base].mean(axis=0)
    angle = np.rad2deg(relative - relative[base].mean(axis=0))
    pbase = power[base].mean(axis=0)
    denom = np.where(np.abs(pbase) < 1, 1, pbase)
    # Keep one actual pre-event window, then sample windows only around events.
    ends = sorted({onset - stride} | {
        round(end, 6) for start, stop, _ in phases
        for end in np.arange(start, min(stop, t[-1]) + 1e-8, stride)
    })
    records = []
    for end in ends:
        idx = (t > end - width + 1e-8) & (t <= end + 1e-8)
        if not np.any(idx):
            continue
        rows = np.arange(len(buses))
        a = angle[idx]
        online = active[idx].all(axis=0)
        extremum = np.where(online, a[np.abs(a).argmax(axis=0), rows], np.nan)
        records.append((end, dp[idx].mean(axis=0), extremum, online))
    times = np.array([rec[0] for rec in records])
    mw = np.array([rec[1] for rec in records])
    angles = np.array([rec[2] for rec in records])
    x = 100 * mw / denom
    online = np.array([rec[3] for rec in records])
    horizontal = mw if plot_mw else x
    count = len(buses)
    cols = 9 if count > 20 else 5
    nrows = -(-count // cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(cols * 2.05, nrows * 1.85 + 1),
                             layout="constrained", squeeze=False)
    colors = ["#21796e", "#ce8428", "#8051a1", "#436fab", "#a3455d", "#6d7845"]
    for i, ax in enumerate(axes.flat):
        if i >= count:
            ax.set_axis_off()
            continue
        ax.scatter(horizontal[0, i], angles[0, i], c="#6b7280", marker="+", s=28, zorder=4)
        for (start, stop, label), color in zip(phases, colors):
            take = (times >= start - 1e-8) & (times <= stop + 1e-8)
            ax.scatter(horizontal[take, i], angles[take, i], s=7, alpha=.75, c=color, label=label)
        ax.axhline(0, color="#cbd2d9", lw=.6)
        ax.axvline(0, color="#cbd2d9", lw=.6)
        ax.tick_params(labelsize=7)
        offline = " · exit" if not online[:, i].all() else ""
        ax.set_title(f"U{i+1} · bus {buses[i]}{offline}", fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=min(len(labels), 3), loc="outside upper center", frameon=False)
    unit = "MW" if plot_mw else "% of own baseline, 1 MW denominator floor"
    fig.supxlabel(f"Power deviation ({unit}) · axes vary by unit")
    fig.supylabel("Signed angle excursion relative to online sources (deg)")
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)
    with (OUT / f"{name}_points.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "unit", "bus", "baseline_mw", "delta_mw", "delta_pct", "angle_deg", "online_entire_window"])
        for j, end in enumerate(times):
            writer.writerows((end, i+1, bus, pbase[i], mw[j, i], x[j, i], angles[j, i], online[j, i])
                             for i, bus in enumerate(buses))


def main():
    folder = GRID39 / "role_scene_batch_v2/fault16_power35_delayed/fixed"
    phases39 = [
        (10, 10.3, "Bus 16 fault / clearing"), (10.3, 12.3, "Bus 35 power reduction"),
        (12.3, 13.3, "Bus 35 restoration")]
    render(folder, "ieee39_fault16_power35", BUSES39, 10, 1, phases39, .2, .1, 1e-6, plot_mw=True)
    case118 = ARCH.parents[1] / "packages/fast-om/openmodelica_vsg/ieee118/data/case118.m"
    gen = case118.read_text().split("mpc.gen = [", 1)[1].split("];", 1)[0]
    buses = [int(line.split()[0]) for line in gen.splitlines() if line.strip() and not line.lstrip().startswith("%")]
    for folder in sorted(OUT.iterdir()):
        if not folder.is_dir() or not (folder / "signals.npz").exists():
            continue
        config = metadata(folder, "scenario")
        events = config["events"]
        onset = min(e["on_s"] for e in events)
        phases = []
        for e in events:
            off = e["off_s"]
            phases.append((e["on_s"], off or e["on_s"] + .4, e["event_id"]))
            if off is not None:
                phases.append((off, off + .35, "After clearing / restoration"))
        render(folder, folder.name, buses, onset, .15, phases, .04, .02, 1e-6)
    for name in ("staged_reference", "wind_more_energy"):
        folder = WIND / name
        result = metadata(folder, "result")
        s = result["schedule_s"]
        phases = [(s["ramp_start"], s["ramp_end"], "Wind ramp"),
                  (s["drop1"], s["drop1"] + 90, "First output loss"),
                  (s["drop2"], s["drop2"] + 90, "Second output loss")]
        exits = [v for v in result["storage_exit_s"] if v is not None]
        if exits:
            phases.extend((start, min(start + 60, result["last_integrated_s"]), f"Storage exit near {start:.0f} s")
                          for start in dict.fromkeys((min(exits), max(exits))))
        render(folder, f"wind_{name}", result["source_buses"], s["ramp_start"], 60,
               phases, 10, 2, 1.)


if __name__ == "__main__":
    main()
