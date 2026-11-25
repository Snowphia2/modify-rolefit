"""将多个 episode 的动态角色切换画成 walker × time 热力图。"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

MAX_STEPS = 2000
STRIDE = 50
N_WALKERS = 9
BOUNDARIES = (200, 700, 1200, 1700)
ROLE_COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True, help="role_classification 结果目录")
    parser.add_argument("--labels", nargs="+", default=None, help="与输入一一对应的标题")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _load(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows = json.loads((path / "window_labels.json").read_text(encoding="utf-8"))
    metrics = json.loads((path / "clustering_metrics.json").read_text(encoding="utf-8"))
    return rows, int(metrics["selected_k"])


def _episode_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    matrix = np.full((N_WALKERS, MAX_STEPS // STRIDE), np.nan)
    for row in rows:
        column = int(row["window_start"]) // STRIDE
        agent = int(row["agent_id"])
        if 0 <= agent < N_WALKERS and 0 <= column < matrix.shape[1]:
            matrix[agent, column] = int(row["role_label"])
    return matrix


def _safe_name(label: str) -> str:
    return "".join(character.lower() if character.isalnum() else "_" for character in label).strip("_")


def plot_result(input_path: Path, title: str, output: Path) -> Path:
    rows, k = _load(input_path)
    by_episode: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_episode[int(row["episode_id"])].append(row)
    episodes = sorted(by_episode)
    columns = 2
    subplot_rows = math.ceil(len(episodes) / columns)
    figure, axes = plt.subplots(subplot_rows, columns, figsize=(16, 3.1 * subplot_rows), squeeze=False, sharex=True, sharey=True)
    color_map = ListedColormap(ROLE_COLORS[:k])
    color_map.set_bad("#d9d9d9")
    norm = BoundaryNorm(np.arange(-0.5, k + 0.5), k)
    image = None
    for axis, episode in zip(axes.flat, episodes):
        matrix = _episode_matrix(by_episode[episode])
        image = axis.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            cmap=color_map,
            norm=norm,
            origin="upper",
            extent=(-STRIDE / 2, MAX_STEPS - STRIDE / 2, N_WALKERS - 0.5, -0.5),
        )
        for boundary in BOUNDARIES:
            axis.axvline(boundary, color="black", linestyle="--", linewidth=1, alpha=0.7)
        length = max(int(row["episode_length"]) for row in by_episode[episode])
        axis.set_title(f"Episode {episode} (length={length})")
        axis.set_yticks(range(N_WALKERS), [f"walker_{agent}" for agent in range(N_WALKERS)])
        axis.set_xticks([0, 200, 700, 1200, 1700, 2000])
        axis.set_xlim(-STRIDE / 2, MAX_STEPS - STRIDE / 2)
        axis.set_xlabel("Window start step")
        axis.set_ylabel("Walker")
    for axis in axes.flat[len(episodes):]:
        axis.set_visible(False)
    if image is None:
        raise ValueError(f"{input_path}: 没有 episode 数据")
    color_bar = figure.colorbar(image, ax=axes.ravel().tolist(), ticks=range(k), fraction=0.02, pad=0.02)
    color_bar.set_label("Cluster role")
    color_bar.set_ticklabels([f"Role {role}" for role in range(k)])
    figure.suptitle(f"{title}: Dynamic Role Timeline", fontsize=17, y=0.995)
    figure.subplots_adjust(left=0.09, right=0.92, top=0.95, bottom=0.05, hspace=0.35, wspace=0.16)
    output_path = output / f"{_safe_name(title)}_timeline.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def main() -> None:
    args = parse_args()
    if args.labels is not None and len(args.labels) != len(args.inputs):
        raise ValueError("--labels 数量必须与 --inputs 相同")
    labels = args.labels or [path.name for path in args.inputs]
    args.output.mkdir(parents=True, exist_ok=True)
    for input_path, label in zip(args.inputs, labels):
        result = plot_result(input_path, label, args.output)
        print(f"已生成：{result}")


if __name__ == "__main__":
    main()
