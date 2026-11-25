"""
EpisodeTerminationMetric：统计 Episode 终止步数

记录每个 episode 结束时的步数，用于评估 episode 长度和提前终止情况。
"""

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetricParams,
    StatisticsConfig,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
    MultiWalkerBaseMetric,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
        MultiWalkerStepTransition,
    )


@dataclass
class EpisodeTerminationParams(BaseMetricParams):
    """
    EpisodeTerminationMetric 参数配置
    """

    pass


class EpisodeTerminationMetric(MultiWalkerBaseMetric):
    """
    EpisodeTerminationMetric：统计 Episode 终止步数

    在 episode 结束时记录终止步数，用于统计：
    - 平均 episode 长度
    - 提前终止的 episode 数量
    """

    # Episode-level metric：在 reset 时保留数据，避免被清空
    preserve_on_reset: bool = True

    def __init__(
        self,
        params: EpisodeTerminationParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "episode_termination",
    ) -> None:
        """
        初始化 EpisodeTerminationMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        # 如果没有提供统计配置，使用默认配置
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg"],
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(
        self, transition: "MultiWalkerStepTransition"
    ) -> float | None:  # type: ignore[override]
        """
        Step 时不记录数据，只在 episode 结束时记录

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: None，不在此处记录数据
        """
        return None

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时记录终止步数

        :param episode_stats: 包含 episode 统计信息的字典，应包含 "step" 字段
        """
        step = episode_stats.get("step")
        if step is not None:
            # 将步数添加到数据列表中
            self._data.append(float(step))

