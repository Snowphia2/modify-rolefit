"""
SystemTotalWaitingTimeTSMetric：系统总等待时间时序 Metric

从 info 中提取系统总等待时间，按 step 存储用于时序分析。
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
class SystemTotalWaitingTimeTSParams(SumoTimeSeriesParams):
    """SystemTotalWaitingTimeTSMetric 参数配置"""

    pass


class SystemTotalWaitingTimeTSMetric(SumoTimeSeriesMetric):
    """统计系统总等待时间，并按 step 保存时序数据"""

    def __init__(
        self,
        params: SystemTotalWaitingTimeTSParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = 'system_total_waiting_time_ts',
    ) -> None:
        if statistics_config is None:
            statistics_config = StatisticsConfig(choices=['avg', 'std', 'max', 'min'])
        super().__init__(params=params, statistics_config=statistics_config, name=name)

    def after_step(self, transition: SumoStepTransition) -> float | None:
        if not transition.infos:
            return None

        info = transition.infos[0]
        system_total_waiting_time = info.get('system_total_waiting_time')
        if system_total_waiting_time is None:
            return None
        return float(system_total_waiting_time)

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        pass
