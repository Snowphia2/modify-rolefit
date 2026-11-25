"""按单机动作对其他机组的频率与相角作用直接分组。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import matplotlib

from role_contribution_sweep import BLOCKS, ROOT, block_name
from role_scene_clusters import COLORS, write_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

METRICS = ("peer_frequency_iae", "peer_angle_iae", "voltage_deviation_iae")
THRESHOLDS = (0., .1, .5, 1.)
QUADRANTS = ("both_improve", "frequency_only", "angle_only", "both_worsen", "near_zero_axis")
CONTRIBUTION_GROUPS = {"both_improve": "joint_support", "frequency_only": "tradeoff",
                       "angle_only": "tradeoff", "both_worsen": "joint_drag"}


def group(freq: float, angle: float, band: float) -> str:
    if abs(freq) <= band or abs(angle) <= band:
        return QUADRANTS[4]
    return QUADRANTS[2 * int(freq < 0) + int(angle < 0)]


def plot(out: Path, rows: list[dict]) -> None:
    panels = ("Bus 14 fault + bus 30 power drop · 10.7 s", "Bus 14 fault + bus 30 power drop · 11.0 s",
              "Bus 8 fault + bus 32 power drop · 11.9 s", "Bus 26 fault · 10.6 s")
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.), sharex=True, sharey=True, layout="constrained")
    for ax, headline, (case, start) in zip(axes.flat, panels, BLOCKS, strict=True):
        for row in rows:
            if row["block"] != block_name(case, start):
                continue
            freq, angle = row["frequency_gain_pct"], row["angle_gain_pct"]
            ax.scatter(freq, angle, c=COLORS[row["cluster"]], s=52, edgecolor="#344557", linewidth=.65, zorder=3)
            if case.startswith("fault14") and row["vsg"] == 1:
                ax.annotate("VSG1", (freq, angle), xytext=(7, 4), textcoords="offset points", fontsize=9)
        ax.axhline(0, color="#7A8997", linewidth=.8)
        ax.axvline(0, color="#7A8997", linewidth=.8)
        ax.set_title(headline, loc="left", color="#253142", fontsize=10)
        ax.grid(linestyle=":", alpha=.35)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Single-VSG damping doubled · effects on the other nine VSGs", color="#213346")
    fig.supxlabel("Frequency error integral reduction (%)")
    fig.supylabel("Relative angle spread integral reduction (%)")
    handles = [Line2D([], [], linestyle="none", marker="o", markeredgecolor="#344557",
                      markerfacecolor=color, label=f"Original C{i}") for i, color in enumerate(COLORS)]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(out / "damping_x2_frequency_angle.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "frequency_angle_quadrants")
    parser.add_argument("--source", type=Path, default=ROOT / "paired_effects.csv")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.source.open() as source:
        for row in csv.DictReader(source):
            if row["complete"] != "True":
                continue
            freq, angle, volts = (
                100 * float(row[f"gain_{key}"]) / float(row[f"baseline_{key}"]) for key in METRICS
            )
            rows.append(dict(block=row["block"], vsg=int(row["vsg"]), bus=row["bus"], cluster=int(row["cluster"]),
                             parameter=row["parameter"], factor=float(row["factor"]),
                             frequency_gain_pct=freq, angle_gain_pct=angle, voltage_gain_pct=volts,
                             own_net_export_change_mj=float(row["own_net_export_change_mj"]),
                             **{f"class_at_{band:g}pct": group(freq, angle, band) for band in THRESHOLDS}))
    write_csv(args.out / "node_action_quadrants.csv", rows)
    counts: dict[tuple, Counter] = defaultdict(Counter)
    for row in rows:
        for key in (("all", row["parameter"], row["factor"], "all"),
                    (row["block"], row["parameter"], row["factor"], row["cluster"])):
            for band in THRESHOLDS:
                counts[(*key, band)][row[f"class_at_{band:g}pct"]] += 1
    write_csv(args.out / "counts.csv", [dict(block=block, parameter=p, factor=f, original_cluster=cluster,
                                           band_pct=band, **{key: hist[key] for key in QUADRANTS})
                                       for (block, p, f, cluster, band), hist in counts.items()])
    contribution_rows = [dict(block=row["block"], parameter=row["parameter"], factor=row["factor"],
                              vsg=row["vsg"], bus=row["bus"], frequency_gain_pct=row["frequency_gain_pct"],
                              angle_gain_pct=row["angle_gain_pct"],
                              contribution=CONTRIBUTION_GROUPS.get(row["class_at_0pct"], ""),
                              signed_outcome=row["class_at_0pct"],
                              near_zero_axis_0p1pct=row["class_at_0.1pct"] == "near_zero_axis") for row in rows]
    write_csv(args.out / "three_contribution_labels.csv", contribution_rows)
    pools: dict[tuple, list[dict]] = defaultdict(list)
    for row in contribution_rows:
        pools[row["block"], row["parameter"], row["factor"]].append(row)
    summary = []
    for (block, parameter, factor), devices in pools.items():
        row = dict(block=block, parameter=parameter, factor=factor,
                   n_near_zero_axis_0p1pct=sum(x["near_zero_axis_0p1pct"] for x in devices))
        for category in dict.fromkeys(CONTRIBUTION_GROUPS.values()):
            members = [f"VSG{x['vsg']}" for x in devices if x["contribution"] == category]
            row[f"n_{category}"] = len(members)
            row[f"vsg_{category}"] = " ".join(members)
        summary.append(row)
    write_csv(args.out / "three_contribution_by_disturbance.csv", summary)
    plot(args.out, [row for row in rows if row["parameter"] == "d" and row["factor"] == 2.])


if __name__ == "__main__":
    main()
