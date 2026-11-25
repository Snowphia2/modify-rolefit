"""
EarlyStopMetric：统计提前终止的 Episode 数量

记录每个 episode 是否提前终止（step != max_cycles），用于评估失败率。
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
class EarlyStopParams(BaseMetricParams):
    """
    EarlyStopMetric 参数配置
    """

    pass


class EarlyStopMetric(MultiWalkerBaseMetric):
    """
    EarlyStopMetric：统计提前终止的 Episode 数量

    在 episode 结束时记录是否提前终止（step != max_cycles），用于统计：
    - 提前终止的 episode 数量（sum）
    - 失败率（avg）
    """

    # Episode-level metric：在 reset 时保留数据，避免被清空
    preserve_on_reset: bool = True

    def __init__(
        self,
        params: EarlyStopParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "early_stop",
    ) -> None:
        """
        初始化 EarlyStopMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        # 如果没有提供统计配置，使用默认配置
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "sum", "avg"],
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
        Episode 结束时记录是否提前终止

        :param episode_stats: 包含 episode 统计信息的字典，应包含 "step" 和 "max_cycles" 字段
        """
        step = episode_stats.get("step")
        max_cycles = episode_stats.get("max_cycles")
        
        if step is not None and max_cycles is not None:
            # 如果 step != max_cycles，说明提前终止，记录 1；否则记录 0
            early_stopped = 1.0 if step != max_cycles else 0.0
            self._data.append(early_stopped)

