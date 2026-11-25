"""并排可视化多组角色聚类结果。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

PHASES = ("normal", "disturbed", "recovery")
COLORS = plt.colormaps["tab10"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="role_classification 结果目录")
    parser.add_argument("--labels", nargs="+", default=None, help="各结果的图标题")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    embedding = np.load(path / "embeddings.npy")
    labels = np.load(path / "role_labels.npy")
    metadata = json.loads((path / "window_labels.json").read_text(encoding="utf-8"))
    metrics = json.loads((path / "clustering_metrics.json").read_text(encoding="utf-8"))
    if len(embedding) != len(labels) or len(labels) != len(metadata):
        raise ValueError(f"{path}: embedding、label 和 metadata 数量不一致")
    k = int(metrics["selected_k"])
    selected = next(item for item in metrics["metrics"] if int(item["k"]) == k)
    return {"path": path, "embedding": embedding, "labels": labels, "metadata": metadata, "k": k, "metrics": selected}


def _axes(count: int) -> tuple[Any, Any]:
    columns = min(2, count)
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(7 * columns, 5.2 * rows), squeeze=False)
    for axis in axes.flat[count:]:
        axis.set_visible(False)
    return figure, axes.flat


def plot_embeddings(results: list[dict[str, Any]], titles: list[str], output: Path) -> None:
    figure, axes = _axes(len(results))
    for axis, result, title in zip(axes, results, titles):
        embedding, labels = result["embedding"], result["labels"]
        for role in range(result["k"]):
            selected = labels == role
            axis.scatter(embedding[selected, 0], embedding[selected, 1], s=8, alpha=0.4, color=COLORS(role), label=f"Role {role} (n={int(selected.sum())})", rasterized=True)
        metric = result["metrics"]
        axis.set_title(f"{title}\nSilhouette={metric['silhouette']:.3f}, DB={metric['davies_bouldin']:.3f}")
        axis.set_xlabel("PCA 1")
        axis.set_ylabel("PCA 2")
        axis.legend(markerscale=2)
        axis.grid(alpha=0.2)
    figure.suptitle("MultiWalker Role Clustering", fontsize=15)
    figure.tight_layout()
    figure.savefig(output / "cluster_scatter.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_agent_roles(results: list[dict[str, Any]], titles: list[str], output: Path) -> None:
    figure, axes = _axes(len(results))
    for axis, result, title in zip(axes, results, titles):
        labels = result["labels"]
        agents = np.asarray([row["agent_id"] for row in result["metadata"]], dtype=int)
        bottom = np.zeros(9)
        for role in range(result["k"]):
            counts = np.asarray([np.sum((agents == agent) & (labels == role)) for agent in range(9)], dtype=float)
            totals = np.asarray([np.sum(agents == agent) for agent in range(9)], dtype=float)
            ratios = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
            axis.bar(range(9), ratios, bottom=bottom, color=COLORS(role), label=f"Role {role}")
            bottom += ratios
        axis.set_title(title)
        axis.set_xlabel("Walker ID")
        axis.set_ylabel("Window proportion")
        axis.set_xticks(range(9))
        axis.set_ylim(0, 1)
        axis.legend()
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Role Composition by Walker", fontsize=15)
    figure.tight_layout()
    figure.savefig(output / "agent_role_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_phase_roles(results: list[dict[str, Any]], titles: list[str], output: Path) -> None:
    figure, axes = _axes(len(results))
    for axis, result, title in zip(axes, results, titles):
        labels = result["labels"]
        phases = np.asarray([row["phase"] for row in result["metadata"]])
        x = np.arange(result["k"])
        bottom = np.zeros(result["k"])
        for phase_index, phase in enumerate(PHASES):
            counts = np.asarray([np.sum((labels == role) & (phases == phase)) for role in range(result["k"])], dtype=float)
            totals = np.asarray([np.sum(labels == role) for role in range(result["k"])], dtype=float)
            ratios = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
            axis.bar(x, ratios, bottom=bottom, color=COLORS(phase_index + 4), label=phase)
            bottom += ratios
        axis.set_title(title)
        axis.set_xlabel("Role")
        axis.set_ylabel("Phase proportion")
        axis.set_xticks(x, [f"Role {role}" for role in x])
        axis.set_ylim(0, 1)
        axis.legend()
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Phase Composition by Role", fontsize=15)
    figure.tight_layout()
    figure.savefig(output / "phase_role_distribution.png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.labels is not None and len(args.labels) != len(args.inputs):
        raise ValueError("--labels 数量必须与 --inputs 相同")
    results = [_load(path) for path in args.inputs]
    titles = args.labels or [f"{path.parent.name} / K={result['k']}" for path, result in zip(args.inputs, results)]
    args.output.mkdir(parents=True, exist_ok=True)
    plot_embeddings(results, titles, args.output)
    plot_agent_roles(results, titles, args.output)
    plot_phase_roles(results, titles, args.output)
    print(f"已生成 3 张图：{args.output}")


if __name__ == "__main__":
    main()
