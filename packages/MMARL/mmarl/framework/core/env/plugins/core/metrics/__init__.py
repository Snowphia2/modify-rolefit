"""
Metric 相关抽象

导出 BaseMetric、MetricSpec、METRIC_REGISTRY 和参数配置基类。
"""

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetric,
    MetricSpec,
    METRIC_REGISTRY,
    BaseParams,
    BaseMetricParams,
    StatisticsConfig,
    StepTransition,
    WandbSummaryType,
    RankGroup,
    RankGroupedMetricParams,
    RankGroupedMetric,
)
from mmarl.framework.core.env.plugins.core.metrics.grouped_adapter import GroupedMetricAdapter
from mmarl.framework.core.env.plugins.core.metrics.statistics import (
    statistics_dicts,
    frequency_distribution_dicts,
    frequency_larger_than_dicts,
)
from mmarl.framework.core.env.plugins.core.metrics.time_series_metric import (
    TimeSeriesMetricParams,
    RankGroupedTimeSeriesParams,
    TimeSeriesData,
    TimeSeriesMetric,
    RankGroupedTimeSeriesMetric,
)

__all__ = [
    "BaseMetric",
    "MetricSpec",
    "METRIC_REGISTRY",
    "BaseParams",
    "BaseMetricParams",
    "StatisticsConfig",
    "StepTransition",
    "WandbSummaryType",
    "RankGroup",
    "RankGroupedMetricParams",
    "RankGroupedMetric",
    "GroupedMetricAdapter",
    "statistics_dicts",
    "frequency_distribution_dicts",
    "frequency_larger_than_dicts",
    # TimeSeries Metric
    "TimeSeriesMetricParams",
    "RankGroupedTimeSeriesParams",
    "TimeSeriesData",
    "TimeSeriesMetric",
    "RankGroupedTimeSeriesMetric",
]
