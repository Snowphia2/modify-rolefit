"""
Episode 电网崩溃指标

统计 Episode 中电网崩溃（destroy）的情况。
当 pandapower 潮流计算无法收敛时，destroy=1.0；正常情况下 destroy=0.0。
"""

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetricParams,
    StatisticsConfig,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.base_metric import (
    MapdnBaseMetric,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.mapdn.mmarl.metrics.base_metric import (
        MapdnStepTransition,
    )


@dataclass
class EpisodeDestroyParams(BaseMetricParams):
    """Episode 电网崩溃指标参数配置"""
    pass


class EpisodeDestroyMetric(MapdnBaseMetric):
    """
    Episode 电网崩溃指标

    统计 Episode 中电网崩溃（destroy）的情况。
    从 infos 中提取 destroy 字段，每 step 收集数据到临时列表，
    episode 结束时取最后一个值（对应原版的"结束时刻"逻辑）。
    
    参考 voltage_control_env.py:
    - 正常情况下：info["destroy"] = 0.0（第 816 行）
    - 潮流计算无法收敛时：info["destroy"] = 1.0（第 277 行）
    """

    # Episode-level metric：在 reset 时保留数据，避免被清空
    preserve_on_reset: bool = True

    def __init__(
        self,
        params: EpisodeDestroyParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "episode_destroy",
    ) -> None:
        """
        初始化 EpisodeDestroyMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg", "sum", "freq_larger_than"],
                freq_larger_than_args={"start_at": 0, "end_at": 1, "step": 0.1},
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

        # 临时存储 episode 内的 destroy 数据
        self._episode_values: list[float] = []

    def after_step(
        self, transition: "MapdnStepTransition"
    ) -> float | None:  # type: ignore[override]
        """
        收集 step-level destroy 数据到临时列表

        :param transition: Step 转换数据结构（MAPDN 专用类型）
        :return: None，不在此处记录到 _data
        """
        # 从 infos 中提取 destroy 字段
        # 遍历所有 agent 的 infos，查找 destroy 字段
        infos = transition.infos
        if not infos:
            return None

        # 查找第一个包含 destroy 字段的 info
        destroy_value = None
        for info in infos:
            if isinstance(info, dict) and "destroy" in info:
                destroy_value = float(info["destroy"])
                break

        # 如果没有找到，默认为 0.0（正常情况）
        if destroy_value is None:
            destroy_value = 0.0

        # 存储到临时列表，不记录到 _data
        self._episode_values.append(destroy_value)
        return None

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时取最后一个值并记录

        :param episode_stats: 包含 episode 统计信息的字典
        """
        if self._episode_values:
            # 取最后一个值（对应原版的"结束时刻"逻辑）
            last_value = self._episode_values[-1]
            self._data.append(float(last_value))
            # 清空临时列表，准备下一个 episode
            self._episode_values.clear()

    def reset(self) -> None:
        """
        重置内部状态

        清空临时存储的 episode 数据。
        父类的 reset() 会根据 preserve_on_reset 标志处理 _data。
        """
        self._episode_values.clear()
        super().reset()
