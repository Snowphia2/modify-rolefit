"""以同一个聚类模型筛选 IEEE39 场景，并绘制设备分布与时间轨迹。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist

from config import FAST_OM_DIR

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FEATURES = ("peer_freq_rms_hz", "relative_angle_swing_deg", "mean_signed_delta_p_over_pset",
            "rms_delta_p_over_pset")
FIT_CASES = ("fault31_50", "fault16_120", "power35_up", "power35_down",
             "fault16_power35_simultaneous", "fault31_power32_delayed")
COLORS = ("#68B8B0", "#F2C46E", "#9168A9")
WINDOW_S = .20
STRIDE_S = .10
TOPOLOGY_WINDOWS = {
    "fault16_power35_delayed": (
        (9.9, "Before the fault"), (10.1, "Just after fault clearing"),
        (10.4, "Just after power drops"), (11.0, "During reduced power"),
        (11.8, "Later in the power reduction"), (13.6, "After power restoration"),
    ),
    "power32_down": (
        (9.9, "Before the power reduction"), (10.2, "Early response"),
        (10.5, "Three clusters first coexist"), (11.3, "During reduced power"),
        (12.2, "After power restoration"), (13.5, "Later response"),
    ),
}


def topology() -> tuple[nx.Graph, list[int], np.ndarray]:
    electrical = json.loads((FAST_OM_DIR / "openmodelica_vsg/data/extracted/topology.json").read_text())["electrical"]
    manifest = json.loads((FAST_OM_DIR / "openmodelica_vsg/build/marl_fault/manifest.json").read_text())
    graph = nx.Graph()
    graph.add_nodes_from(range(1, 40))
    for device in electrical["devices"]:
        if device["kind"] not in {"Three-Phase PI Section Line", "Three-Phase Transformer (Two Windings)"}:
            continue
        buses = sorted({item["bus"] for terminal in device["terminals"] for item in terminal["buses"]})
        if len(buses) == 2:
            graph.add_edge(*buses)
        elif device["sid"] != "2812":
            raise ValueError(f"Unmapped branch: {device['sid']}")
    graph.add_edge(40, 39)  # VSG1 源侧无编号，通过 2812 接入母线 39。
    assert nx.is_connected(graph) and graph.number_of_edges() == 47
    sources = {x["sid"]: x for x in electrical["vsg_connections"]}
    attachments = [sources[sid]["direct_measurement_buses"][0]
                   if sources[sid]["direct_measurement_buses"] else 40 for sid in manifest["machine_ids"]]
    return graph, attachments, np.asarray(manifest["pset_w"])


def features(path: Path, pset: np.ndarray, *, window_s: float = WINDOW_S, stride_s: float = STRIDE_S,
             stop_s: float = 16.) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path / "signals.npz") as data:
        t, freq, phase, power = (data[k] for k in ("time", "frequency", "theta", "power"))
    if not np.isfinite(t).all() or t[-1] < 9.9:
        raise ValueError(f"Trace does not cover the pre-event baseline: {path}")
    base = np.median(power[(t >= 9 - 1e-8) & (t < 10 - 1e-8)], axis=0)
    peer = freq - np.median(freq, axis=1, keepdims=True)
    relative_phase = np.rad2deg(phase - np.mean(phase, axis=1, keepdims=True))
    delta_p = (power - base) / pset
    last = int(np.floor(10 * min(t[-1] + 1e-8, stop_s)))
    start = 96 if window_s == WINDOW_S else 100
    ends = np.arange(start, last + 1, round(10 * stride_s)) / 10
    values = []
    for end in ends:
        selected = (t >= end - window_s - 1e-8) & (t <= end + 1e-8)
        values.append(np.stack((np.sqrt(np.mean(peer[selected]**2, axis=0)),
                                np.ptp(relative_phase[selected], axis=0), np.mean(delta_p[selected], axis=0),
                                np.sqrt(np.mean(delta_p[selected]**2, axis=0))), axis=1))
    return ends, np.asarray(values)


def transformed(x: np.ndarray) -> np.ndarray:
    # 固定随特征记录的物理尺度，压缩极端峰值，保留功率方向。
    return np.arcsinh(x / np.array([.01, .5, .01, .01]))


def fit_centers(x: np.ndarray, k: int) -> np.ndarray:
    best = np.inf
    best_centers = None
    for seed in range(12):
        centers, labels = kmeans2(x, k, iter=70, minit="++", missing="raise", rng=seed)
        loss = float(np.sum((x - centers[labels])**2))
        if loss < best:
            best, best_centers = loss, centers
    assert best_centers is not None
    # C0→C2 按离群频差中心排序，编号只在这一套模型内有意义。
    return best_centers[np.argsort(best_centers[:, 0])]


def silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    distance = cdist(x, x)
    groups = np.unique(labels)
    if len(groups) < 2:
        return float("nan")
    scores = np.zeros(len(x))
    for cluster in groups:
        own = labels == cluster
        if own.sum() == 1:
            continue
        a = distance[own][:, own].sum(axis=1) / (own.sum() - 1)
        b = np.min([distance[own][:, labels == other].mean(axis=1)
                    for other in groups if other != cluster], axis=0)
        scores[own] = (b - a) / np.maximum(a, b)
    return float(scores.mean())


def longest_run(mask: np.ndarray) -> int:
    padded = np.diff(np.r_[False, mask, False].astype(int))
    sizes = np.flatnonzero(padded == -1) - np.flatnonzero(padded == 1)
    return int(sizes.max(initial=0))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(out: Path, case: str, ends: np.ndarray, labels: np.ndarray, attachment: list[int], graph: nx.Graph,
         *, windows: tuple[tuple[float, str], ...] | None = None, headline: str | None = None,
         window_s: float = WINDOW_S, suffix: str = "", scenario_path: Path | None = None,
         cluster_names: tuple[str, str, str] = ("C0", "C1", "C2")) -> None:
    path = scenario_path or out / case / "fixed" / "scenario.json"
    spec = json.loads(path.read_text())
    windows = windows or TOPOLOGY_WINDOWS.get(case, tuple((t, "") for t in (9.9, 10.1, 10.5, 11.0, 12.0, 13.5)))
    layout = nx.spring_layout(graph, seed=39)
    event_buses = {e["target"] for e in spec["events"]}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.8), layout="constrained")
    snapshots = {int(np.abs(ends - time).argmin()): caption for time, caption in windows
                 if ends[0] - 1e-8 <= time <= ends[-1] + 1e-8}
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (snap, caption) in zip(axes.flat, sorted(snapshots.items()), strict=False):
        nx.draw_networkx_edges(graph, layout, ax=ax, edge_color="#BDC8D1", width=.9)
        nx.draw_networkx_nodes(graph, layout, ax=ax, node_size=64, node_color="#E8EDF0")
        if event_buses:
            nx.draw_networkx_nodes(graph, layout, nodelist=sorted(event_buses), ax=ax, node_size=230,
                                   node_color="none", edgecolors="#344454", linewidths=1, node_shape="s")
        nx.draw_networkx_nodes(graph, layout, nodelist=attachment, ax=ax, node_size=150,
                               node_color=[COLORS[i] for i in labels[snap]], edgecolors="white")
        nx.draw_networkx_labels(graph, layout, ax=ax, font_size=7, font_color="#182635",
                                labels={i: "T→39" if i == 40 else str(i) for i in graph.nodes})
        title = f"{ends[snap]:.1f} s"
        if caption:
            title += f"  ·  {caption}"
        ax.set_title(title, fontsize=11, fontweight="medium", color="#253142")
    legend = [Patch(facecolor=color, label=name) for color, name in zip(COLORS, cluster_names, strict=True)]
    if event_buses:
        legend.append(Line2D([], [], linestyle="none", marker="s", markerfacecolor="none",
                             markeredgecolor="#344454", label="Disturbance bus"))
    fig.legend(handles=legend, loc="outside lower center", ncol=len(legend), frameon=False,
               title=f"Times mark the end of each {window_s * 1000:g} ms window · Fixed nominal M/D", title_fontsize=9)
    title = {"fault16_power35_delayed": "Bus 16 fault, then an 80 MW power drop at bus 35",
             "power32_down": "80 MW power drop at bus 32"}.get(case, case)
    fig.suptitle(headline or title, fontsize=16, color="#253142")
    fig.savefig(out / f"{case}_topology{suffix}.png", dpi=155)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    graph, attachment, pset = topology()
    data = {(p.parent.parent.name, p.parent.name): features(p.parent, pset)
            for p in sorted(out.glob("*/*/result.json"))}
    trained = np.concatenate([values[(ends >= 10.0) & (ends <= 14.0)]
                              for (case, method), (ends, values) in data.items()
                              if case in FIT_CASES and method == "fixed"]).reshape(-1, len(FEATURES))
    train_x = transformed(trained)
    center = train_x.mean(axis=0)
    scale = train_x.std(axis=0)
    train_x = (train_x - center) / scale
    test_x = np.concatenate([values[(ends >= 10.) & (ends <= 14.)] for (case, method), (ends, values)
                             in data.items() if case not in FIT_CASES and case != "normal" and method == "fixed"])
    test_x = (transformed(test_x.reshape(-1, len(FEATURES))) - center) / scale
    models = {k: fit_centers(train_x, k) for k in (2, 3, 4, 5)}
    scores = {k: silhouette(test_x, cdist(test_x, m).argmin(axis=1)) for k, m in models.items()}
    centers = models[3]
    records = []
    summaries = []
    states = {}
    for (case, method), (ends, values) in data.items():
        x = (transformed(values.reshape(-1, len(FEATURES))) - center) / scale
        labels = cdist(x, centers).argmin(axis=1).reshape(values.shape[:2])
        states[case, method] = ends, labels
        during = (ends > 10) & (ends <= 13.5)
        three = np.array([len(set(row)) == 3 for row in labels[during]])
        temporal = np.array([sum(a != b for a, b in zip(row, row[1:])) for row in labels[during].T])
        summaries.append(dict(case=case, method=method, fit=case in FIT_CASES,
                              three_cluster_windows=int(three.sum()), longest_three_windows=longest_run(three),
                              switching_devices=int(np.count_nonzero(temporal)),
                              cluster_switches=int(temporal.sum())))
        for index, time in enumerate(ends):
            for slot, bus in enumerate(attachment):
                records.append(dict(case=case, method=method, end_s=time, vsg=slot+1,
                                    attachment_bus=bus if bus != 40 else "transformer_to_39",
                                    cluster=int(labels[index, slot]),
                                    **dict(zip(FEATURES, values[index, slot].tolist(), strict=True))))
    write_csv(out / "window_clusters.csv", records)
    write_csv(out / "case_screen.csv", summaries)
    candidates = sorted((row for row in summaries if row["method"] == "fixed" and not row["fit"]
                         and row["case"] != "normal"),
                        key=lambda row: (row["longest_three_windows"], row["three_cluster_windows"],
                                         row["switching_devices"]), reverse=True)[:2]
    model = dict(features=FEATURES, fit_cases=FIT_CASES, scale=scale.tolist(), center=center.tolist(),
                 standardized_centers=centers.tolist(), holdout_silhouette=scores,
                 feature_window_s=WINDOW_S, stride_s=STRIDE_S, candidates=candidates)
    (out / "cluster_model.json").write_text(json.dumps(model, indent=2) + "\n")
    for candidate in candidates:
        case = candidate["case"]
        ends, labels = states[case, "fixed"]
        plot(out, case, ends, labels, attachment, graph)
    print(json.dumps(model, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
