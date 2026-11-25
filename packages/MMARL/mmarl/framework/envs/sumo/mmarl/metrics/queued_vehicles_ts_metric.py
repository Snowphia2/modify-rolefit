"""
QueuedVehiclesTSMetric：排队车辆总数时序 Metric

统计所有交通信号灯的排队车辆总数（halting vehicles），按 step 存储用于时序分析。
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
class QueuedVehiclesTSParams(SumoTimeSeriesParams):
    """QueuedVehiclesTSMetric 参数配置"""

    pass


class QueuedVehiclesTSMetric(SumoTimeSeriesMetric):
    """统计所有交通信号灯的排队车辆总数，并按 step 保存时序数据"""

    def __init__(
        self,
        params: QueuedVehiclesTSParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = 'queued_vehicles_ts',
    ) -> None:
        if statistics_config is None:
            statistics_config = StatisticsConfig(choices=['avg', 'std', 'max', 'min'])
        super().__init__(params=params, statistics_config=statistics_config, name=name)

    def after_step(self, transition: SumoStepTransition) -> float | None:
        root_env = transition.env.root_env
        if not hasattr(root_env, 'traffic_signals') or root_env.traffic_signals is None:
            return None

        total_queued = sum(
            ts.get_total_queued() for ts in root_env.traffic_signals.values()
        )
        return float(total_queued)

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        pass
