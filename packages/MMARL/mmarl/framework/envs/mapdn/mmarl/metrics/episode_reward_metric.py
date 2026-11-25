"""
EpisodeRewardMetric：统计 Episode 累计奖励

在 episode 结束时记录累计奖励，用于评估策略性能。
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
class EpisodeRewardParams(BaseMetricParams):
    """
    EpisodeRewardMetric 参数配置
    """

    pass


class EpisodeRewardMetric(MapdnBaseMetric):
    """
    EpisodeRewardMetric：统计 Episode 累计奖励

    在 episode 结束时从 root_env.sum_rewards 获取累计奖励并记录。
    用于统计：
    - 平均 episode 累计奖励
    - 奖励分布情况
    """

    # Episode-level metric：在 reset 时保留数据，避免被清空
    preserve_on_reset: bool = True

    def __init__(
        self,
        params: EpisodeRewardParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "episode_reward",
    ) -> None:
        """
        初始化 EpisodeRewardMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        # 如果没有提供统计配置，使用默认配置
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

    def after_step(
        self, transition: "MapdnStepTransition"
    ) -> float | None:  # type: ignore[override]
        """
        Step 时不记录数据，只在 episode 结束时记录

        :param transition: Step 转换数据结构（MAPDN 专用类型）
        :return: None，不在此处记录数据
        """
        return None

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时记录累计奖励

        :param episode_stats: 包含 episode 统计信息的字典
        """
        # 尝试从 episode_stats 获取累计奖励
        sum_rewards = episode_stats.get("sum_rewards")
        
        # 如果 episode_stats 中没有，尝试从 root_env 获取
        if sum_rewards is None:
            # 注意：on_episode_end 时可能无法直接访问 transition
            # 这里先尝试从 episode_stats 获取，如果不行则返回
            # 实际使用时，框架会在 episode 结束时将 sum_rewards 放入 episode_stats
            return
        
        # 将累计奖励添加到数据列表中
        self._data.append(float(sum_rewards))
