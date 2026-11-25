"""
TimeSeriesMetric 基类：支持按 step 存储数据的时序分析 Metric

设计原则：
- 按 step 存储数据，支持时序可视化
- 支持多 episode 聚合（每个 step 的值取平均）
- 支持按 rank 分组的时序数据
- 与现有 BaseMetric 兼容，同时提供统计和时序功能
"""

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetric,
    BaseMetricParams,
    StatisticsConfig,
    StepTransition,
    RankGroup,
)


# ════════════════════════════════════════════════════════════════
# 【参数配置】
# ════════════════════════════════════════════════════════════════


@dataclass
class TimeSeriesMetricParams(BaseMetricParams):
    """
    TimeSeries Metric 参数配置

    :param max_steps: 最大步数限制（避免内存溢出，默认 5000）
    """

    max_steps: int = 5000


@dataclass
class RankGroupedTimeSeriesParams(TimeSeriesMetricParams):
    """
    分组 TimeSeries Metric 参数配置

    :param groups: Rank 分组列表
    :param include_overall: 是否同时输出总体统计
    """

    groups: list[RankGroup] = field(default_factory=list)
    include_overall: bool = True


# ════════════════════════════════════════════════════════════════
# 【时序数据结构】
# ════════════════════════════════════════════════════════════════


@dataclass
class TimeSeriesData:
    """
    时序数据容器

    存储按 step 组织的数据，支持多 episode 聚合。
    """

    # step -> [episode1_value, episode2_value, ...]
    step_values: dict[int, list[float]] = field(default_factory=dict)
    # 当前 episode 计数
    episode_count: int = 0

    def add_value(self, step: int, value: float) -> None:
        """添加一个数据点"""
        if step not in self.step_values:
            self.step_values[step] = []
        self.step_values[step].append(value)

    def get_averaged_series(self) -> dict[int, float]:
        """
        获取平均后的时序数据

        :return: step -> 平均值 的字典
        """
        result: dict[int, float] = {}
        for step, values in self.step_values.items():
            if values:
                result[step] = float(np.mean(values))
        return result

    def get_series_with_std(self) -> dict[int, tuple[float, float]]:
        """
        获取带标准差的时序数据

        :return: step -> (平均值, 标准差) 的字典
        """
        result: dict[int, tuple[float, float]] = {}
        for step, values in self.step_values.items():
            if values:
                mean_val = float(np.mean(values))
                std_val = float(np.std(values)) if len(values) > 1 else 0.0
                result[step] = (mean_val, std_val)
        return result

    def clear(self) -> None:
        """清空数据"""
        self.step_values.clear()
        self.episode_count = 0

    def new_episode(self) -> None:
        """开始新的 episode"""
        self.episode_count += 1


# ════════════════════════════════════════════════════════════════
# 【TimeSeriesMetric 基类】
# ════════════════════════════════════════════════════════════════


class TimeSeriesMetric(BaseMetric):
    """
    TimeSeriesMetric 基类：支持按 step 存储数据的时序分析

    继承 BaseMetric，同时提供时序数据收集功能。

    设计原则：
    - 双重存储：既存储原始数据（用于统计），也存储时序数据（用于绘图）
    - 消除特殊情况：reset 时自动标记新 episode
    - 数据驱动：子类只需实现 extract_value() 提取数据

    使用方式：
        class MyTSMetric(TimeSeriesMetric):
            def extract_value(self, transition) -> float | None:
                return transition.env.root_env.some_value
    """

    # 默认在 reset 时保留数据（用于 eval 场景）
    preserve_on_reset: bool = True

    def __init__(
        self,
        params: TimeSeriesMetricParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "",
    ) -> None:
        """
        初始化 TimeSeriesMetric

        :param params: 参数配置
        :param statistics_config: 统计配置
        :param name: Metric 名称
        """
        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

        self._ts_params = params or TimeSeriesMetricParams()
        # 时序数据存储
        self._time_series = TimeSeriesData()

    def step(self, transition: StepTransition) -> None:
        """
        公共接口：处理一个 step 的数据采集

        同时存储到原始数据和时序数据。

        :param transition: Step 转换数据结构
        """
        value = self.after_step(transition)
        if value is not None:
            # 存储到原始数据（用于统计）
            self._data.append(value)

            # 存储到时序数据（用于绘图）
            current_step = self._get_current_step(transition)
            if current_step is not None:
                self._time_series.add_value(current_step, value)

    def _get_current_step(self, transition: StepTransition) -> int | None:
        """
        从 transition 中获取当前 step 号

        优先从 infos 中获取，回退到环境属性。

        :param transition: Step 转换数据结构
        :return: 当前 step 号，如果无法获取则返回 None
        """
        # 优先从 infos 中获取（第一个 agent 的 info）
        if transition.infos and len(transition.infos) > 0:
            info = transition.infos[0]
            if isinstance(info, dict):
                # 尝试多种常见的 step 字段名
                for key in ["step", "current_step", "timestep", "t"]:
                    if key in info:
                        return int(info[key])

        # 回退：从环境属性获取
        env = transition.env
        if hasattr(env, "current_step"):
            return int(env.current_step)
        if hasattr(env, "_step"):
            return int(env._step)

        # 最后回退：从 root_env 获取
        if hasattr(env, "root_env") and env.root_env is not None:
            root_env = env.root_env
            if hasattr(root_env, "current_step"):
                return int(root_env.current_step)
            if hasattr(root_env, "_step"):
                return int(root_env._step)

        return None

    @abstractmethod
    def after_step(self, transition: StepTransition) -> float | None:
        """
        每个 step 结束时调用，提取并返回一个数据值

        子类必须实现此方法。

        :param transition: Step 转换数据结构
        :return: 要统计的数据值，或 None 跳过本次记录
        """
        pass

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时调用

        标记新 episode，用于时序数据的多 episode 聚合。

        :param episode_stats: 包含 episode 统计信息的字典
        """
        self._time_series.new_episode()

    def reset(self) -> None:
        """
        重置内部状态

        如果 preserve_on_reset=False，则清空数据。
        """
        if not self.preserve_on_reset:
            self._data.clear()
            self._time_series.clear()

    # ════════════════════════════════════════════════════════════════
    # 时序数据访问接口
    # ════════════════════════════════════════════════════════════════

    def get_time_series_data(self) -> dict[int, float]:
        """
        获取平均后的时序数据

        :return: step -> 平均值 的字典
        """
        return self._time_series.get_averaged_series()

    def get_time_series_with_std(self) -> dict[int, tuple[float, float]]:
        """
        获取带标准差的时序数据

        :return: step -> (平均值, 标准差) 的字典
        """
        return self._time_series.get_series_with_std()

    def get_episode_count(self) -> int:
        """获取已完成的 episode 数量"""
        return self._time_series.episode_count

    def result(self) -> dict[str, float | Any]:
        """
        获取当前 metric 的结果

        除了统计结果外，还包含时序数据的元信息。

        :return: metric 结果字典
        """
        result = self.compute_statistics()

        # 添加时序数据元信息
        ts_data = self.get_time_series_data()
        if ts_data:
            result[f"{self.name}_ts_steps"] = len(ts_data)
            result[f"{self.name}_ts_episodes"] = self.get_episode_count()

        return result


# ════════════════════════════════════════════════════════════════
# 【Rank 分组 TimeSeries Metric】
# ════════════════════════════════════════════════════════════════


class RankGroupedTimeSeriesMetric(TimeSeriesMetric):
    """
    支持按 rank 分组的 TimeSeries Metric

    每个 rank 组独立存储时序数据，支持分组绘图和分析。
    """

    def __init__(
        self,
        params: RankGroupedTimeSeriesParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "",
    ) -> None:
        """
        初始化 RankGroupedTimeSeriesMetric

        :param params: 分组参数配置
        :param statistics_config: 统计配置
        :param name: Metric 名称
        """
        if params is None:
            raise ValueError(
                "RankGroupedTimeSeriesMetric requires RankGroupedTimeSeriesParams."
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

        self._grouped_params = params
        self._groups = params.groups
        self._include_overall = params.include_overall

        # 初始化分组时序数据存储
        self._group_time_series: dict[str, TimeSeriesData] = {
            group.name: TimeSeriesData() for group in self._groups
        }

        # 构建 rank -> group_name 映射
        self._rank_to_group: dict[int, str] = {}
        for group in self._groups:
            for rank in group.ranks:
                if rank in self._rank_to_group:
                    raise ValueError(f"Rank {rank} is duplicated in multiple groups.")
                self._rank_to_group[rank] = group.name

    def step(self, transition: StepTransition) -> None:
        """
        公共接口：处理一个 step 的数据采集（分组版本）

        :param transition: Step 转换数据结构
        """
        rank = transition.env.env_rank
        value = self.after_step(transition)

        if value is not None:
            current_step = self._get_current_step(transition)

            # 存储到对应分组
            if rank in self._rank_to_group:
                group_name = self._rank_to_group[rank]
                if current_step is not None:
                    self._group_time_series[group_name].add_value(current_step, value)

            # 同时存储到总体（可选）
            if self._include_overall:
                self._data.append(value)
                if current_step is not None:
                    self._time_series.add_value(current_step, value)

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """Episode 结束时标记新 episode"""
        self._time_series.new_episode()
        for ts_data in self._group_time_series.values():
            ts_data.new_episode()

    def reset(self) -> None:
        """重置内部状态"""
        if not self.preserve_on_reset:
            self._data.clear()
            self._time_series.clear()
            for ts_data in self._group_time_series.values():
                ts_data.clear()

    # ════════════════════════════════════════════════════════════════
    # 分组时序数据访问接口
    # ════════════════════════════════════════════════════════════════

    def get_group_time_series_data(self, group_name: str) -> dict[int, float]:
        """
        获取指定分组的平均时序数据

        :param group_name: 分组名称
        :return: step -> 平均值 的字典
        """
        if group_name not in self._group_time_series:
            raise ValueError(
                f"Group '{group_name}' not found. "
                f"Available: {list(self._group_time_series.keys())}"
            )
        return self._group_time_series[group_name].get_averaged_series()

    def get_all_groups_time_series_data(self) -> dict[str, dict[int, float]]:
        """
        获取所有分组的平均时序数据

        :return: group_name -> (step -> 平均值) 的嵌套字典
        """
        return {
            group_name: ts_data.get_averaged_series()
            for group_name, ts_data in self._group_time_series.items()
        }

    def get_group_names(self) -> list[str]:
        """获取所有分组名称"""
        return list(self._group_time_series.keys())


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════


__all__ = [
    "TimeSeriesMetricParams",
    "RankGroupedTimeSeriesParams",
    "TimeSeriesData",
    "TimeSeriesMetric",
    "RankGroupedTimeSeriesMetric",
]
