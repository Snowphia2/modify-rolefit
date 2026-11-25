"""
WaitingTimeTSMetric：平均等待时间时序 Metric

从 SUMO 车辆等待时间中提取系统平均等待时间，按 step 存储用于时序分析。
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
class WaitingTimeTSParams(SumoTimeSeriesParams):
    """WaitingTimeTSMetric 参数配置"""

    pass


class WaitingTimeTSMetric(SumoTimeSeriesMetric):
    """统计所有车辆的平均等待时间，并按 step 保存时序数据"""

    def __init__(
        self,
        params: WaitingTimeTSParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = 'waiting_time_ts',
    ) -> None:
        if statistics_config is None:
            statistics_config = StatisticsConfig(choices=['avg', 'std', 'max', 'min'])
        super().__init__(params=params, statistics_config=statistics_config, name=name)

    def after_step(self, transition: SumoStepTransition) -> float | None:
        root_env = transition.env.root_env
        sumo = root_env.sumo  # type: ignore[assignment]

        vehicles = sumo.vehicle.getIDList()  # type: ignore[attr-defined]
        if not vehicles:
            return 0.0

        waiting_times = [
            sumo.vehicle.getWaitingTime(veh_id)  # type: ignore[attr-defined]
            for veh_id in vehicles
        ]
        return float(sum(waiting_times) / len(waiting_times))

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        pass
