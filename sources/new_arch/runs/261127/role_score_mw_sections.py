"""Show time-directed changes between short window snapshots."""
import csv

import matplotlib.pyplot as plt

from role_score_mw import OUT

SECTIONS = [
    ("Fault on at 10.00 s", ("9.9", "10.05", "10.2")),
    ("Power reduction at 10.30 s", ("10.3", "10.5", "11.0", "12.1")),
    ("Power restored at 12.30 s", ("12.3", "12.5", "12.9", "13.3")),
]


def main():
    with (OUT / "scores.csv").open() as handle:
        points = {(float(r["window_end_s"]), int(r["unit"])):
                  (float(r["delta_mw"]), float(r["angle_signed_deg"]))
                  for r in csv.DictReader(handle)}
    # Add early windows with the same baseline and feature definitions.
    import numpy as np
    from role_score_mw import TRACE, relative_angle, signed_extremum

    with np.load(TRACE / "signals.npz") as data:
        t = data["time"]
        base = (t >= 9) & (t < 10)
        power = data["power"]
        dp = (power - power[base].mean(axis=0)) / 1e6
        angle = relative_angle(data["theta"], data["active_agents"])
        angle = np.rad2deg(angle - angle[base].mean(axis=0))
    for end in (9.9, 10.05):
        idx = (t > end - .2) & (t <= end)
        points.update({(end, i + 1): (dp[idx, i].mean(), signed_extremum(angle[idx, i]))
                       for i in range(dp.shape[1])})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True,
                             layout="constrained")
    markers = ("o", "s", "^", "D")
    selected = []
    for ax, (title, times) in zip(axes, SECTIONS):
        ax.set_title(title)
        ax.axhline(0, color="#b7bec7", lw=.7)
        ax.axvline(0, color="#b7bec7", lw=.7)
        ax.grid(alpha=.17)
        for j, raw in enumerate(times):
            ax.scatter([], [], marker=markers[j], color="#626d78", label=f"{float(raw):.2f} s")
        ax.legend(loc="lower right", fontsize=8)
        for i, color in enumerate(plt.get_cmap("tab10").colors, 1):
            coords = [points[float(end), i] for end in times]
            selected.extend((title, end, i, *pt) for end, pt in zip(times, coords))
            for j, (x, y) in enumerate(coords):
                ax.scatter(x, y, color=color, marker=markers[j], s=27, zorder=3)
            for a, b in zip(coords, coords[1:]):
                ax.annotate("", xy=b, xytext=a, arrowprops=dict(
                    arrowstyle="->", color=color, lw=1.35, shrinkA=2, shrinkB=4))
    handles = [axes[0].plot([], [], color=c, marker="o", label=f"U{i}")[0]
               for i, c in enumerate(plt.get_cmap("tab10").colors, 1)]
    fig.legend(handles=handles, loc="outside lower center", ncol=10, frameon=False)
    fig.supxlabel("Signed active power deviation (MW)")
    fig.supylabel("Signed relative angle excursion (deg)")
    fig.savefig(OUT / "time_sections_mw.png", dpi=180)
    with (OUT / "time_sections_mw.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stage", "window_end_s", "unit", "delta_mw", "angle_deg"])
        writer.writerows(selected)


if __name__ == "__main__":
    main()
