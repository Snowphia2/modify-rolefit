"""
SUMO Metrics 模块

提供 SUMO 环境的 Metric 实现。
"""

from mmarl.framework.core.env.plugins.core.metrics import METRIC_REGISTRY
from .base_metric import SumoBaseMetric, SumoStepTransition
from .waiting_time_metric import WaitingTimeMetric, WaitingTimeParams
from .queue_length_metric import QueueLengthMetric, QueueLengthParams
from .average_speed_metric import AverageSpeedMetric, AverageSpeedParams
from .time_series_base_metric import SumoTimeSeriesMetric, SumoTimeSeriesParams
from .waiting_time_ts_metric import WaitingTimeTSMetric, WaitingTimeTSParams
from .queued_vehicles_ts_metric import QueuedVehiclesTSMetric, QueuedVehiclesTSParams
from .queue_growth_rate_ts_metric import (
    QueueGrowthRateTSMetric,
    QueueGrowthRateTSParams,
)
from .system_total_waiting_time_metric import (
    SystemTotalWaitingTimeMetric,
    SystemTotalWaitingTimeParams,
)
from .system_total_waiting_time_ts_metric import (
    SystemTotalWaitingTimeTSMetric,
    SystemTotalWaitingTimeTSParams,
)

# ════════════════════════════════════════════════════════════════
# 注册 Metrics
# ════════════════════════════════════════════════════════════════
METRIC_REGISTRY['sumo.waiting_time'] = WaitingTimeMetric
METRIC_REGISTRY['sumo.queue_length'] = QueueLengthMetric
METRIC_REGISTRY['sumo.average_speed'] = AverageSpeedMetric
METRIC_REGISTRY['sumo.system_total_waiting_time'] = SystemTotalWaitingTimeMetric
METRIC_REGISTRY['sumo.waiting_time_ts'] = WaitingTimeTSMetric
METRIC_REGISTRY['sumo.queued_vehicles_ts'] = QueuedVehiclesTSMetric
METRIC_REGISTRY['sumo.queue_growth_rate_ts'] = QueueGrowthRateTSMetric
METRIC_REGISTRY['sumo.system_total_waiting_time_ts'] = SystemTotalWaitingTimeTSMetric

__all__ = [
    'SumoBaseMetric',
    'SumoStepTransition',
    'SumoTimeSeriesMetric',
    'WaitingTimeMetric',
    'QueueLengthMetric',
    'AverageSpeedMetric',
    'SystemTotalWaitingTimeMetric',
    'WaitingTimeTSMetric',
    'QueuedVehiclesTSMetric',
    'QueueGrowthRateTSMetric',
    'SystemTotalWaitingTimeTSMetric',
    'WaitingTimeParams',
    'QueueLengthParams',
    'AverageSpeedParams',
    'SystemTotalWaitingTimeParams',
    'SumoTimeSeriesParams',
    'WaitingTimeTSParams',
    'QueuedVehiclesTSParams',
    'QueueGrowthRateTSParams',
    'SystemTotalWaitingTimeTSParams',
]
