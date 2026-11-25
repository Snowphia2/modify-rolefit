"""
时序图绘制器

支持按 rank 绘制时序数据的折线图，标注扰动触发点和恢复稳态点。
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ════════════════════════════════════════════════════════════════
# 【配置类】
# ════════════════════════════════════════════════════════════════


@dataclass
class PlotConfig:
    """
    绘图配置

    :param figure_size: 图片尺寸 (width, height)
    :param dpi: 分辨率
    :param line_width: 线条宽度
    :param font_size: 字体大小
    :param show_std: 是否显示标准差阴影
    :param alpha: 透明度
    :param ylim: Y 轴范围 (ymin, ymax)，None 表示自动计算
    """

    figure_size: tuple[float, float] = (12, 6)
    dpi: int = 150
    line_width: float = 1.5
    font_size: int = 10
    show_std: bool = False
    alpha: float = 0.7
    ylim: tuple[float, float] | None = None


# ════════════════════════════════════════════════════════════════
# 【时序图绘制器】
# ════════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════════
# 【Phase 颜色映射】
# ════════════════════════════════════════════════════════════════

# Phase 编码到颜色的映射
PHASE_COLORS = {
    0: "#1f77b4",  # steady: 蓝色
    1: "#ff7f0e",  # transient: 橙色
    2: "#d62728",  # collapse: 红色
}

PHASE_NAMES = {
    0: "steady",
    1: "transient",
    2: "collapse",
}


class TimeSeriesPlotter:
    """
    时序图绘制器

    支持绘制多个 rank 的时序数据，标注扰动窗口和恢复点。
    支持按 phase 分段着色，直观展示稳态→暂态→稳态的过渡。
    """

    def __init__(self, config: PlotConfig | None = None) -> None:
        """
        初始化时序图绘制器

        :param config: 绘图配置
        """
        self.config = config or PlotConfig()

    def _plot_with_phase_coloring(
        self,
        ax: plt.Axes,
        steps: list[int],
        values: list[float],
        phase_data: dict[int, int],
    ) -> None:
        """
        按 phase 分段绘制曲线，每段用不同颜色

        :param ax: matplotlib 轴对象
        :param steps: step 列表（已排序）
        :param values: 对应的值列表
        :param phase_data: step -> phase_code 映射
        """
        if not steps:
            return

        # 找到 phase 变化的断点
        segments: list[tuple[int, int, int]] = []  # (start_idx, end_idx, phase_code)
        current_phase = phase_data.get(steps[0], 0)
        segment_start = 0

        for i, step in enumerate(steps):
            phase = phase_data.get(step, current_phase)
            if phase != current_phase:
                # Phase 变化，保存当前段
                segments.append((segment_start, i - 1, current_phase))
                segment_start = i
                current_phase = phase

        # 添加最后一段
        segments.append((segment_start, len(steps) - 1, current_phase))

        # 绘制每个段
        for start_idx, end_idx, phase_code in segments:
            # 包含一个重叠点保证连续（除了最后一段）
            if end_idx < len(steps) - 1:
                seg_steps = steps[start_idx : end_idx + 2]
                seg_values = values[start_idx : end_idx + 2]
            else:
                seg_steps = steps[start_idx : end_idx + 1]
                seg_values = values[start_idx : end_idx + 1]

            color = PHASE_COLORS.get(phase_code, "#1f77b4")
            phase_name = PHASE_NAMES.get(phase_code, "unknown")

            # 只在第一段添加 label（避免图例重复）
            label = phase_name if start_idx == 0 else ""
            ax.plot(
                seg_steps,
                seg_values,
                color=color,
                linewidth=self.config.line_width,
                alpha=self.config.alpha,
                label=label,
            )

    def plot_time_series(
        self,
        time_series_data: dict[int, float],  # step -> value
        title: str,
        ylabel: str,
        output_path: Path,
        disturbance_windows: list[dict[str, int]] | None = None,
        recovery_points: list[int] | None = None,
        show_std: dict[int, float] | None = None,  # step -> std
        step_range: tuple[int, int] | None = None,  # (min_step, max_step) 数据范围过滤
        phase_data: dict[int, int] | None = None,  # step -> phase_code (0=steady, 1=transient, 2=collapse)
        ylim: tuple[float, float] | None = None,  # (ymin, ymax) Y 轴范围，None 表示自动
    ) -> None:
        """
        绘制单个时序图

        :param time_series_data: 时序数据（step -> value）
        :param title: 图表标题
        :param ylabel: y 轴标签
        :param output_path: 输出路径
        :param disturbance_windows: 扰动窗口列表 [{"trigger_step": int, "restore_step": int}]
        :param recovery_points: 恢复稳态点列表（step 号）
        :param show_std: 标准差数据（可选）
        :param step_range: 数据范围过滤 (min_step, max_step)，只显示此范围内的数据
        :param phase_data: phase 数据（用于分段着色）
        :param ylim: Y 轴范围 (ymin, ymax)，None 表示自动计算
        """
        if not time_series_data:
            return

        # 数据范围过滤
        if step_range is not None:
            min_step, max_step = step_range
            time_series_data = {
                step: value
                for step, value in time_series_data.items()
                if min_step <= step <= max_step
            }
            if show_std is not None:
                show_std = {
                    step: std
                    for step, std in show_std.items()
                    if min_step <= step <= max_step
                }
            if recovery_points is not None:
                recovery_points = [
                    step for step in recovery_points if min_step <= step <= max_step
                ]

        if not time_series_data:
            return

        # 准备数据
        steps = sorted(time_series_data.keys())
        values = [time_series_data[s] for s in steps]

        # 创建图表
        fig, ax = plt.subplots(figsize=self.config.figure_size, dpi=self.config.dpi)

        # 绘制主折线（按 phase 分段着色或单色）
        if phase_data:
            self._plot_with_phase_coloring(ax, steps, values, phase_data)
        else:
            ax.plot(
                steps,
                values,
                linewidth=self.config.line_width,
                alpha=self.config.alpha,
                label="Value",
            )

        # 绘制标准差阴影（如果提供）
        if show_std and self.config.show_std:
            stds = [show_std.get(s, 0.0) for s in steps]
            upper = [v + s for v, s in zip(values, stds)]
            lower = [v - s for v, s in zip(values, stds)]
            ax.fill_between(
                steps,
                lower,
                upper,
                alpha=0.2,
                label="±1 std",
            )

        # 标注扰动窗口
        if disturbance_windows:
            for window in disturbance_windows:
                trigger = window.get("trigger_step")
                restore = window.get("restore_step")
                if trigger is not None:
                    ax.axvline(
                        x=trigger,
                        color="red",
                        linestyle="--",
                        linewidth=1.5,
                        alpha=0.7,
                        label="Disturbance"
                        if trigger == disturbance_windows[0]["trigger_step"]
                        else "",
                    )
                if restore is not None:
                    ax.axvline(
                        x=restore,
                        color="green",
                        linestyle="--",
                        linewidth=1.5,
                        alpha=0.7,
                        label="Restore"
                        if restore == disturbance_windows[0].get("restore_step")
                        else "",
                    )

        # 标注恢复点
        if recovery_points:
            for recovery_step in recovery_points:
                if recovery_step in time_series_data:
                    ax.scatter(
                        recovery_step,
                        time_series_data[recovery_step],
                        color="green",
                        marker="o",
                        s=100,
                        zorder=5,
                        label="Recovery" if recovery_step == recovery_points[0] else "",
                    )

        # 设置标签和标题
        ax.set_xlabel("Step", fontsize=self.config.font_size)
        ax.set_ylabel(ylabel, fontsize=self.config.font_size)
        ax.set_title(title, fontsize=self.config.font_size + 2)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=self.config.font_size - 2)

        # 设置 x 轴范围（如果指定了 step_range）
        if step_range is not None:
            ax.set_xlim(step_range)

        # 设置 y 轴范围（如果指定了 ylim）
        if ylim is not None:
            ax.set_ylim(ylim)

        # 保存图片
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=self.config.dpi)
        plt.close(fig)

    def plot_multiple_ranks(
        self,
        rank_data: dict[int, dict[int, float]],  # rank -> (step -> value)
        title: str,
        ylabel: str,
        output_path: Path,
        disturbance_windows: list[dict[str, int]] | None = None,
        recovery_points: dict[int, list[int]] | None = None,  # rank -> recovery_points
        show_std: dict[int, dict[int, float]] | None = None,  # rank -> (step -> std)
        step_range: tuple[int, int] | None = None,  # (min_step, max_step) 数据范围过滤
        phase_data: dict[int, dict[int, int]] | None = None,  # rank -> (step -> phase_code)
        ylim: tuple[float, float] | None = None,  # (ymin, ymax) Y 轴范围，None 表示自动
    ) -> None:
        """
        绘制多个 rank 的时序图（子图）

        :param rank_data: 按 rank 组织的时序数据
        :param title: 图表标题
        :param ylabel: y 轴标签
        :param output_path: 输出路径
        :param disturbance_windows: 扰动窗口列表
        :param recovery_points: 按 rank 组织的恢复点
        :param show_std: 按 rank 组织的标准差数据
        :param step_range: 数据范围过滤 (min_step, max_step)，只显示此范围内的数据
        :param phase_data: phase 数据（用于分段着色）
        :param ylim: Y 轴范围 (ymin, ymax)，None 表示自动计算
        """
        if not rank_data:
            return

        # 数据范围过滤
        if step_range is not None:
            min_step, max_step = step_range
            filtered_rank_data: dict[int, dict[int, float]] = {}
            for rank, ts_data in rank_data.items():
                filtered_data = {
                    step: value
                    for step, value in ts_data.items()
                    if min_step <= step <= max_step
                }
                if filtered_data:
                    filtered_rank_data[rank] = filtered_data
            rank_data = filtered_rank_data

            if show_std is not None:
                filtered_show_std: dict[int, dict[int, float]] = {}
                for rank, std_data in show_std.items():
                    filtered_std = {
                        step: std
                        for step, std in std_data.items()
                        if min_step <= step <= max_step
                    }
                    if filtered_std:
                        filtered_show_std[rank] = filtered_std
                show_std = filtered_show_std if filtered_show_std else None

            if recovery_points is not None:
                filtered_recovery_points: dict[int, list[int]] = {}
                for rank, points in recovery_points.items():
                    filtered_points = [
                        step for step in points if min_step <= step <= max_step
                    ]
                    if filtered_points:
                        filtered_recovery_points[rank] = filtered_points
                recovery_points = filtered_recovery_points if filtered_recovery_points else None

        if not rank_data:
            return

        n_ranks = len(rank_data)
        ranks = sorted(rank_data.keys())

        # 计算子图布局（尽量接近正方形）
        n_cols = int(np.ceil(np.sqrt(n_ranks)))
        n_rows = int(np.ceil(n_ranks / n_cols))

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(
                self.config.figure_size[0] * n_cols,
                self.config.figure_size[1] * n_rows,
            ),
            dpi=self.config.dpi,
        )

        # 如果只有一个子图，axes 不是数组
        if n_ranks == 1:
            axes = [axes]
        else:
            axes = axes.flatten()

        for idx, rank in enumerate(ranks):
            ax = axes[idx]
            ts_data = rank_data[rank]

            if not ts_data:
                ax.text(0.5, 0.5, f"Rank {rank}\nNo data", ha="center", va="center")
                ax.set_title(f"Rank {rank}", fontsize=self.config.font_size)
                continue

            steps = sorted(ts_data.keys())
            values = [ts_data[s] for s in steps]

            # 绘制折线（按 phase 分段着色或单色）
            rank_phase_data = phase_data.get(rank) if phase_data else None
            if rank_phase_data:
                self._plot_with_phase_coloring(ax, steps, values, rank_phase_data)
            else:
                ax.plot(
                    steps,
                    values,
                    linewidth=self.config.line_width,
                    alpha=self.config.alpha,
                )

            # 绘制标准差阴影
            if show_std and rank in show_std and self.config.show_std:
                rank_std = show_std[rank]
                stds = [rank_std.get(s, 0.0) for s in steps]
                upper = [v + s for v, s in zip(values, stds)]
                lower = [v - s for v, s in zip(values, stds)]
                ax.fill_between(steps, lower, upper, alpha=0.2)

            # 标注扰动窗口
            if disturbance_windows:
                for window in disturbance_windows:
                    trigger = window.get("trigger_step")
                    restore = window.get("restore_step")
                    if trigger is not None:
                        ax.axvline(
                            x=trigger,
                            color="red",
                            linestyle="--",
                            linewidth=1.5,
                            alpha=0.7,
                        )
                    if restore is not None:
                        ax.axvline(
                            x=restore,
                            color="green",
                            linestyle="--",
                            linewidth=1.5,
                            alpha=0.7,
                        )

            # 标注恢复点
            if recovery_points and rank in recovery_points:
                for recovery_step in recovery_points[rank]:
                    if recovery_step in ts_data:
                        ax.scatter(
                            recovery_step,
                            ts_data[recovery_step],
                            color="green",
                            marker="o",
                            s=100,
                            zorder=5,
                        )

            ax.set_xlabel("Step", fontsize=self.config.font_size)
            ax.set_ylabel(ylabel, fontsize=self.config.font_size)
            ax.set_title(f"Rank {rank}", fontsize=self.config.font_size)
            ax.grid(True, alpha=0.3)

            # 设置 x 轴范围（如果指定了 step_range）
            if step_range is not None:
                ax.set_xlim(step_range)

            # 设置 y 轴范围（如果指定了 ylim）
            if ylim is not None:
                ax.set_ylim(ylim)

        # 设置总标题
        fig.suptitle(title, fontsize=self.config.font_size + 4, y=0.995)

        # 调整布局
        plt.tight_layout()

        # 保存图片
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=self.config.dpi)
        plt.close(fig)

    def plot_by_rank_separate(
        self,
        rank_data: dict[int, dict[int, float]],  # rank -> (step -> value)
        title_template: str,  # 例如 "Package Angular Velocity - Rank {rank}"
        ylabel: str,
        output_dir: Path,
        disturbance_windows: list[dict[str, int]] | None = None,
        recovery_points: dict[int, list[int]] | None = None,
        show_std: dict[int, dict[int, float]] | None = None,
        step_range: tuple[int, int] | None = None,  # (min_step, max_step) 数据范围过滤
        phase_data: dict[int, dict[int, int]] | None = None,  # rank -> (step -> phase_code)
        ylim: tuple[float, float] | None = None,  # (ymin, ymax) Y 轴范围，None 表示自动
    ) -> None:
        """
        为每个 rank 单独绘制一张图

        :param rank_data: 按 rank 组织的时序数据
        :param title_template: 标题模板（包含 {rank} 占位符）
        :param ylabel: y 轴标签
        :param output_dir: 输出目录
        :param disturbance_windows: 扰动窗口列表
        :param recovery_points: 按 rank 组织的恢复点
        :param show_std: 按 rank 组织的标准差数据
        :param step_range: 数据范围过滤 (min_step, max_step)，只显示此范围内的数据
        :param phase_data: phase 数据（用于分段着色）
        :param ylim: Y 轴范围 (ymin, ymax)，None 表示自动计算
        """
        for rank, ts_data in rank_data.items():
            title = title_template.format(rank=rank)
            output_path = output_dir / f"rank_{rank}.png"

            rank_recovery_points = (
                recovery_points.get(rank) if recovery_points else None
            )
            rank_std = show_std.get(rank) if show_std else None
            rank_phase_data = phase_data.get(rank) if phase_data else None

            self.plot_time_series(
                time_series_data=ts_data,
                title=title,
                ylabel=ylabel,
                output_path=output_path,
                disturbance_windows=disturbance_windows,
                recovery_points=rank_recovery_points,
                show_std=rank_std,
                step_range=step_range,
                phase_data=rank_phase_data,
                ylim=ylim,
            )


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════


__all__ = [
    "TimeSeriesPlotter",
    "PlotConfig",
]
