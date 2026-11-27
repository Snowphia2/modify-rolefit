from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np
from scipy.integrate import trapezoid
from scipy.spatial.distance import cdist
from role_scene_clusters import fit_centers, silhouette
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("sources/new_arch/results/261126/fast_om_wind39_functional_roles")
case = root / "staged_reference"
out = root / "dropout_signed_clusters"
out.mkdir(exist_ok=True)
m = json.loads((case / "result.json").read_text())
with np.load(case / "signals.npz") as z:
    t, p, theta, active = [z[k] for k in ("time", "power", "theta", "active")]
rows = []
for bus, event in zip(m["source_buses"][2:], m["storage_exit_s"]):
    if event is None:
        continue
    for offset in range(-30, 65, 5):
        end = event + offset
        mask = (t >= end - 30) & (t <= end)
        if not mask.any():
            continue
        live = active[mask].all(0)
        # Rebase all machines at the start of the window and use a fixed online cohort.
        a = theta[mask] - theta[mask][0]
        a = np.rad2deg(a - a[:, live].mean(1, keepdims=True))
        pre = (t >= event - 35) & (t < event - 30)
        dp = p[mask] - p[pre].mean(0)
        tt = t[mask]
        span = tt[-1] - tt[0]
        for j, b in enumerate(m["source_buses"]):
            rows.append(
                dict(
                    exit_bus=bus,
                    exit_s=event,
                    offset_s=offset,
                    bus=b,
                    online_at_end=bool(active[mask][-1, j]),
                    full_window_online=bool(live[j]),
                    delta_mw=float(trapezoid(dp[:, j], tt) / span) if live[j] else None,
                    mean_signed_angle_deg=float(trapezoid(a[:, j], tt) / span)
                    if live[j]
                    else None,
                    signed_angle_change_deg=float(a[-1, j]) if live[j] else None,
                    cluster=None,
                )
            )
rank = [r for r in rows if r["full_window_online"]]
x = np.array([[r["delta_mw"], r["mean_signed_angle_deg"]] for r in rank])
cal = np.array([r["exit_bus"] in (30, 31, 32) for r in rank])
z = np.arcsinh(x / np.array([1.0, 0.05]))
mu = z[cal].mean(0)
sd = z[cal].std(0)
z = (z - mu) / sd
scores = {}
for k in (2, 3, 4):
    c = fit_centers(z[cal], k)
    lab = cdist(z, c).argmin(1)
    scores[k] = silhouette(z[~cal], lab[~cal])
    if k == 3:
        labels, centers = lab, c
for r, label in zip(rank, labels, strict=True):
    r["cluster"] = f"P{label}"
with (out / "windows.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
fig, axes = plt.subplots(
    2, 3, figsize=(12, 7), layout="constrained", sharex=True, sharey=True
)
for ax, bus in zip(axes.flat, [30, 31, 32, 34, 33, 35], strict=True):
    for k, col in enumerate(("#16796b", "#b36d17", "#7543a1")):
        sel = np.array([r["exit_bus"] == bus for r in rank]) & (labels == k)
        ax.scatter(*x[sel].T, color=col, s=17, alpha=0.67, label=f"P{k}")
    ax.axhline(0, color="#8B98A4", lw=0.7)
    ax.axvline(0, color="#8B98A4", lw=0.7)
    ax.set_title(f"Storage exit at bus {bus}")
fig.supxlabel("Mean active-power change vs. pre-exit reference (MW)")
fig.supylabel("Mean signed relative angle change (deg)")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    loc="outside upper center",
    ncol=3,
    frameon=False,
)
fig.savefig(out / "signed_angle_clusters.png", dpi=175)
summary = {}
for bus in (30, 31, 32, 34, 33, 35):
    summary[bus] = {
        str(q): dict(
            Counter(
                r["cluster"]
                for r in rank
                if r["exit_bus"] == bus and r["offset_s"] == q
            )
        )
        for q in (0, 30, 60)
    }
data = dict(
    total=len(rows),
    clustered=len(rank),
    holdout_silhouette=scores,
    centers_mw_deg=(np.sinh(centers * sd + mu) * [1, 0.05]).tolist(),
    snapshot_groups=summary,
)
(out / "summary.json").write_text(json.dumps(data, indent=2))
print(json.dumps(data))
