"""
QueueGrowthRateTSMetric：排队车辆变化率时序 Metric

统计所有交通信号灯排队车辆总数的变化率（辆/秒），用于提前预警拥堵失稳。
"""

from dataclasses import dataclass
from typing import Any

from mmarl.framework.core.env.plugins.core.metrics.base_metric import StatisticsConfig
from mmarl.framework.envs.sumo.mmarl.metrics.base_metric import SumoStepTransition
from mmarl.framework.envs.sumo.mmarl.metrics.time_series_base_metric import (
    SumoTimeSeriesMetric,
    SumoTimeSeriesParams,
)


@dataclass
class QueueGrowthRateTSParams(SumoTimeSeriesParams):
    """QueueGrowthRateTSMetric 参数配置"""

    pass


class QueueGrowthRateTSMetric(SumoTimeSeriesMetric):
    """
    统计排队车辆总数变化率（辆/秒）。

    正值表示队列增长，负值表示队列消散。
    """

    preserve_on_reset: bool = True

    def __init__(
        self,
        params: QueueGrowthRateTSParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = 'queue_growth_rate_ts',
    ) -> None:
        if statistics_config is None:
            statistics_config = StatisticsConfig(choices=['avg', 'std', 'max', 'min'])
        super().__init__(params=params, statistics_config=statistics_config, name=name)
        self._prev_total_queued: float | None = None

    def after_step(self, transition: SumoStepTransition) -> float | None:
        root_env = transition.env.root_env
        if not hasattr(root_env, 'traffic_signals') or root_env.traffic_signals is None:
            return None

        total_queued = float(
            sum(ts.get_total_queued() for ts in root_env.traffic_signals.values())
        )
        if self._prev_total_queued is None:
            self._prev_total_queued = total_queued
            return 0.0

        delta_time = float(getattr(root_env, 'delta_time', 1) or 1)
        growth_rate = (total_queued - self._prev_total_queued) / delta_time
        self._prev_total_queued = total_queued
        return growth_rate

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        pass

    def reset(self) -> None:
        super().reset()
        self._prev_total_queued = None
