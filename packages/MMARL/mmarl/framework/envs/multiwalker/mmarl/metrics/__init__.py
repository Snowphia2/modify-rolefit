"""
MultiWalker 专用 Metric

提供 MultiWalker 环境的专用统计指标。
"""

from mmarl.framework.core.env.plugins.core.metrics import METRIC_REGISTRY
from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
    MultiWalkerBaseMetric,
    MultiWalkerStepTransition,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.package_angle_metric import (
    PackageAngleMetric,
    PackageAngleParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.grouped_package_angle_metric import (
    GroupedPackageAngleMetric,
    GroupedPackageAngleParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.delta_angle_metric import (
    DeltaAngleMetric,
    DeltaAngleParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.package_progress_metric import (
    PackageProgressMetric,
    PackageProgressParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.episode_termination_metric import (
    EpisodeTerminationMetric,
    EpisodeTerminationParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.early_stop_metric import (
    EarlyStopMetric,
    EarlyStopParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.delta_delta_angle_metric import (
    DeltaDeltaAngleMetric,
    DeltaDeltaAngleParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.time_series_base_metric import (
    MultiWalkerTimeSeriesMetric,
    MultiWalkerTimeSeriesParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.package_angular_velocity_ts_metric import (
    PackageAngularVelocityTSMetric,
    PackageAngularVelocityTSParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.package_y_ts_metric import (
    PackageYTSMetric,
    PackageYTSParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.package_y_velocity_ts_metric import (
    PackageYVelocityTSMetric,
    PackageYVelocityTSParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.phase_ts_metric import (
    PhaseTSMetric,
    PhaseTSParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.package_angle_ts_metric import (
    PackageAngleTSMetric,
    PackageAngleTSParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.package_angle_derivative_ts_metric import (
    PackageAngleDerivativeTSMetric,
    PackageAngleDerivativeTSParams,
)

# ==============================================
# 【注册 MultiWalker Metrics】
# ==============================================

METRIC_REGISTRY["multiwalker.package_angle"] = PackageAngleMetric
METRIC_REGISTRY["multiwalker.grouped_package_angle"] = GroupedPackageAngleMetric
METRIC_REGISTRY["multiwalker.delta_angle"] = DeltaAngleMetric
METRIC_REGISTRY["multiwalker.delta_delta_angle"] = DeltaDeltaAngleMetric
METRIC_REGISTRY["multiwalker.package_progress"] = PackageProgressMetric
METRIC_REGISTRY["multiwalker.episode_termination"] = EpisodeTerminationMetric
METRIC_REGISTRY["multiwalker.early_stop"] = EarlyStopMetric
# TimeSeries Metrics
METRIC_REGISTRY["multiwalker.package_angular_velocity_ts"] = (
    PackageAngularVelocityTSMetric
)
METRIC_REGISTRY["multiwalker.package_y_ts"] = PackageYTSMetric
METRIC_REGISTRY["multiwalker.package_y_velocity_ts"] = PackageYVelocityTSMetric
METRIC_REGISTRY["multiwalker.phase_ts"] = PhaseTSMetric
METRIC_REGISTRY["multiwalker.package_angle_ts"] = PackageAngleTSMetric
METRIC_REGISTRY["multiwalker.package_angle_derivative_ts"] = (
    PackageAngleDerivativeTSMetric
)

__all__ = [
    "MultiWalkerBaseMetric",
    "MultiWalkerStepTransition",
    "PackageAngleMetric",
    "PackageAngleParams",
    "GroupedPackageAngleMetric",
    "GroupedPackageAngleParams",
    "DeltaAngleMetric",
    "DeltaAngleParams",
    "DeltaDeltaAngleMetric",
    "DeltaDeltaAngleParams",
    "PackageProgressMetric",
    "PackageProgressParams",
    "EpisodeTerminationMetric",
    "EpisodeTerminationParams",
    "EarlyStopMetric",
    "EarlyStopParams",
    # TimeSeries Metrics
    "MultiWalkerTimeSeriesMetric",
    "MultiWalkerTimeSeriesParams",
    "PackageAngularVelocityTSMetric",
    "PackageAngularVelocityTSParams",
    "PackageYTSMetric",
    "PackageYTSParams",
    "PackageYVelocityTSMetric",
    "PackageYVelocityTSParams",
    "PhaseTSMetric",
    "PhaseTSParams",
    "PackageAngleTSMetric",
    "PackageAngleTSParams",
    "PackageAngleDerivativeTSMetric",
    "PackageAngleDerivativeTSParams",
]
