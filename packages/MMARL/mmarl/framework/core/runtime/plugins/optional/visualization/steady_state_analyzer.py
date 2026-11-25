"""
稳态分析器

基于时序数据判定稳态并计算恢复时间。
"""

from dataclasses import dataclass
from typing import Any

import numpy as np


# ════════════════════════════════════════════════════════════════
# 【配置类】
# ════════════════════════════════════════════════════════════════


@dataclass
class SteadyStateConfig:
    """
    稳态判定配置

    :param window_size: 滑动窗口大小（用于判定稳态）
    :param velocity_threshold: 角速度阈值（rad/s，低于此值认为稳定）
    :param variance_threshold: 方差阈值（低于此值认为稳定）
    :param min_stable_steps: 最小稳定步数（连续满足条件才判定为稳态）
    """

    window_size: int = 10
    velocity_threshold: float = 0.1  # rad/s
    variance_threshold: float = 0.05
    min_stable_steps: int = 10


@dataclass
class RecoveryTimeResult:
    """
    恢复时间计算结果

    :param rank: Rank 编号
    :param disturbance_window_idx: 扰动窗口索引
    :param trigger_step: 扰动触发步
    :param recovery_step: 恢复稳态步（None 表示未恢复）
    :param recovery_time: 恢复时间（步数，None 表示未恢复）
    """

    rank: int
    disturbance_window_idx: int
    trigger_step: int
    recovery_step: int | None
    recovery_time: int | None


# ════════════════════════════════════════════════════════════════
# 【稳态分析器】
# ════════════════════════════════════════════════════════════════


class SteadyStateAnalyzer:
    """
    稳态分析器

    基于时序数据判定稳态并计算恢复时间。
    主要用于分析角速度数据，判断系统是否回到稳态。
    """

    def __init__(self, config: SteadyStateConfig | None = None) -> None:
        """
        初始化稳态分析器

        :param config: 稳态判定配置
        """
        self.config = config or SteadyStateConfig()

    def is_steady_state(
        self,
        values: list[float],
        window_size: int | None = None,
    ) -> bool:
        """
        判定给定值序列是否处于稳态

        条件（需同时满足）：
        1. 最近 window_size 步的均值 < threshold
        2. 最近 window_size 步的方差 < variance_threshold

        :param values: 值序列（例如角速度）
        :param window_size: 滑动窗口大小（默认使用配置值）
        :return: 是否处于稳态
        """
        window = window_size or self.config.window_size

        if len(values) < window:
            return False

        # 取最近 window 步
        recent = values[-window:]

        # 计算均值（绝对值）
        mean_abs = np.mean([abs(v) for v in recent])

        # 计算方差
        variance = np.var(recent)

        # 判定条件
        return bool(
            mean_abs < self.config.velocity_threshold
            and variance < self.config.variance_threshold
        )

    def find_recovery_step(
        self,
        time_series: dict[int, float],  # step -> value
        trigger_step: int,
        max_search_step: int | None = None,
    ) -> int | None:
        """
        查找恢复稳态的步数

        从 trigger_step 之后开始搜索，找到第一个满足稳态条件的步。

        :param time_series: 时序数据（step -> value）
        :param trigger_step: 扰动触发步
        :param max_search_step: 最大搜索步数（None 表示搜索到最后）
        :return: 恢复稳态的步数，如果未找到则返回 None
        """
        steps = sorted(time_series.keys())
        values = [time_series[s] for s in steps]

        # 找到 trigger_step 的位置
        trigger_idx = None
        for i, step in enumerate(steps):
            if step >= trigger_step:
                trigger_idx = i
                break

        if trigger_idx is None:
            return None

        # 从 trigger_step 之后开始搜索
        search_end = len(steps)
        if max_search_step is not None:
            for i, step in enumerate(steps[trigger_idx:], start=trigger_idx):
                if step > max_search_step:
                    search_end = i
                    break

        # 滑动窗口搜索
        for i in range(trigger_idx + self.config.min_stable_steps, search_end):
            # 检查从当前步开始的 window 步是否满足稳态条件
            window_start = max(trigger_idx, i - self.config.window_size + 1)
            window_values = values[window_start : i + 1]

            if self.is_steady_state(window_values):
                return steps[i]

        return None

    def calculate_recovery_times(
        self,
        time_series: dict[int, float],  # step -> value
        disturbance_windows: list[
            dict[str, int]
        ],  # [{"trigger_step": int, "restore_step": int}]
    ) -> list[RecoveryTimeResult]:
        """
        计算所有扰动窗口的恢复时间

        :param time_series: 时序数据（step -> value）
        :param disturbance_windows: 扰动窗口列表
        :return: 恢复时间结果列表
        """
        results: list[RecoveryTimeResult] = []

        for idx, window in enumerate(disturbance_windows):
            trigger_step = window.get("trigger_step")
            restore_step = window.get("restore_step")

            if trigger_step is None:
                continue

            # 查找恢复步（限制在 restore_step 之前，如果提供了的话）
            max_search = restore_step if restore_step is not None else None
            recovery_step = self.find_recovery_step(
                time_series, trigger_step, max_search
            )

            recovery_time = None
            if recovery_step is not None:
                recovery_time = recovery_step - trigger_step

            results.append(
                RecoveryTimeResult(
                    rank=-1,  # 需要外部设置
                    disturbance_window_idx=idx,
                    trigger_step=trigger_step,
                    recovery_step=recovery_step,
                    recovery_time=recovery_time,
                )
            )

        return results

    def analyze_multiple_ranks(
        self,
        rank_data: dict[int, dict[int, float]],  # rank -> (step -> value)
        disturbance_windows: list[dict[str, int]],
    ) -> dict[int, list[RecoveryTimeResult]]:
        """
        分析多个 rank 的恢复时间

        :param rank_data: 按 rank 组织的时序数据
        :param disturbance_windows: 扰动窗口列表
        :return: rank -> 恢复时间结果列表 的字典
        """
        results: dict[int, list[RecoveryTimeResult]] = {}

        for rank, time_series in rank_data.items():
            rank_results = self.calculate_recovery_times(
                time_series, disturbance_windows
            )
            # 设置 rank
            for result in rank_results:
                result.rank = rank
            results[rank] = rank_results

        return results

    def generate_summary(
        self,
        all_results: dict[int, list[RecoveryTimeResult]],  # rank -> results
        rank_groups: dict[str, list[int]] | None = None,  # group_name -> ranks
    ) -> dict[str, Any]:
        """
        生成分析摘要

        :param all_results: 所有 rank 的恢复时间结果
        :param rank_groups: Rank 分组（例如 {"small": [0,1,2], "large": [3,4,5]}）
        :return: 摘要字典
        """
        summary: dict[str, Any] = {
            "per_rank": [],
            "summary": {},
        }

        # 按 rank 统计
        for rank, results in all_results.items():
            recovery_times = [
                r.recovery_time for r in results if r.recovery_time is not None
            ]
            avg_recovery_time = (
                float(np.mean(recovery_times)) if recovery_times else None
            )

            summary["per_rank"].append(
                {
                    "rank": rank,
                    "recovery_times": recovery_times,
                    "avg_recovery_time": avg_recovery_time,
                    "num_windows": len(results),
                    "num_recovered": len(recovery_times),
                }
            )

        # 按分组统计（如果提供了分组）
        if rank_groups:
            for group_name, ranks in rank_groups.items():
                group_recovery_times: list[int] = []
                for rank in ranks:
                    if rank in all_results:
                        for result in all_results[rank]:
                            if result.recovery_time is not None:
                                group_recovery_times.append(result.recovery_time)

                if group_recovery_times:
                    summary["summary"][f"avg_recovery_time_{group_name}"] = float(
                        np.mean(group_recovery_times)
                    )
                    summary["summary"][f"num_recovered_{group_name}"] = len(
                        group_recovery_times
                    )

        return summary


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════


__all__ = [
    "SteadyStateAnalyzer",
    "SteadyStateConfig",
    "RecoveryTimeResult",
]
