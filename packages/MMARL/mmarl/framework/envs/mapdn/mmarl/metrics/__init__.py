"""
MAPDN 指标系统

提供 MAPDN 环境的指标实现。
"""

from mmarl.framework.core.env.plugins.core.metrics import METRIC_REGISTRY
from mmarl.framework.envs.mapdn.mmarl.metrics.base_metric import (
    MapdnBaseMetric,
    MapdnStepTransition,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.voltage_deviation_metric import (
    VoltageDeviationMetric,
    VoltageDeviationParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.reactive_power_metric import (
    ReactivePowerMetric,
    ReactivePowerParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.line_loading_metric import (
    LineLoadingMetric,
    LineLoadingParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.voltage_violation_metric import (
    VoltageViolationMetric,
    VoltageViolationParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.control_action_metric import (
    ControlActionMetric,
    ControlActionParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_termination_metric import (
    EpisodeTerminationMetric,
    EpisodeTerminationParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.early_stop_metric import (
    EarlyStopMetric,
    EarlyStopParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_voltage_deviation_metric import (
    EpisodeVoltageDeviationMetric,
    EpisodeVoltageDeviationParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_reward_metric import (
    EpisodeRewardMetric,
    EpisodeRewardParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_voltage_out_of_control_metric import (
    EpisodeVoltageOutOfControlMetric,
    EpisodeVoltageOutOfControlParams,
    EpisodeLowerVoltageViolationMetric,
    EpisodeLowerVoltageViolationParams,
    EpisodeUpperVoltageViolationMetric,
    EpisodeUpperVoltageViolationParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_controllable_ratio_metric import (
    EpisodeControllableRatioMetric,
    EpisodeControllableRatioParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_average_voltage_metric import (
    EpisodeAverageVoltageMetric,
    EpisodeAverageVoltageParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_max_voltage_deviation_metric import (
    EpisodeMaxVoltageDropDeviationMetric,
    EpisodeMaxVoltageDropDeviationParams,
    EpisodeMaxVoltageRiseDeviationMetric,
    EpisodeMaxVoltageRiseDeviationParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_line_loss_metric import (
    EpisodeLineLossMetric,
    EpisodeLineLossParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_q_loss_metric import (
    EpisodeQLossMetric,
    EpisodeQLossParams,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.episode_destroy_metric import (
    EpisodeDestroyMetric,
    EpisodeDestroyParams,
)

# ==============================================
# 【注册 MAPDN Metrics】
# ==============================================

METRIC_REGISTRY["mapdn.voltage_deviation"] = VoltageDeviationMetric
METRIC_REGISTRY["mapdn.reactive_power"] = ReactivePowerMetric
METRIC_REGISTRY["mapdn.line_loading"] = LineLoadingMetric
METRIC_REGISTRY["mapdn.voltage_violation"] = VoltageViolationMetric
METRIC_REGISTRY["mapdn.control_action"] = ControlActionMetric
METRIC_REGISTRY["mapdn.episode_termination"] = EpisodeTerminationMetric
METRIC_REGISTRY["mapdn.early_stop"] = EarlyStopMetric
METRIC_REGISTRY["mapdn.episode_voltage_deviation"] = EpisodeVoltageDeviationMetric
METRIC_REGISTRY["mapdn.episode_reward"] = EpisodeRewardMetric
METRIC_REGISTRY["mapdn.episode_voltage_out_of_control"] = EpisodeVoltageOutOfControlMetric
METRIC_REGISTRY["mapdn.episode_lower_voltage_violation"] = EpisodeLowerVoltageViolationMetric
METRIC_REGISTRY["mapdn.episode_upper_voltage_violation"] = EpisodeUpperVoltageViolationMetric
METRIC_REGISTRY["mapdn.episode_controllable_ratio"] = EpisodeControllableRatioMetric
METRIC_REGISTRY["mapdn.episode_average_voltage"] = EpisodeAverageVoltageMetric
METRIC_REGISTRY["mapdn.episode_max_voltage_drop_deviation"] = EpisodeMaxVoltageDropDeviationMetric
METRIC_REGISTRY["mapdn.episode_max_voltage_rise_deviation"] = EpisodeMaxVoltageRiseDeviationMetric
METRIC_REGISTRY["mapdn.episode_line_loss"] = EpisodeLineLossMetric
METRIC_REGISTRY["mapdn.episode_q_loss"] = EpisodeQLossMetric
METRIC_REGISTRY["mapdn.episode_destroy"] = EpisodeDestroyMetric

__all__ = [
    "MapdnBaseMetric",
    "MapdnStepTransition",
    "VoltageDeviationMetric",
    "VoltageDeviationParams",
    "ReactivePowerMetric",
    "ReactivePowerParams",
    "LineLoadingMetric",
    "LineLoadingParams",
    "VoltageViolationMetric",
    "VoltageViolationParams",
    "ControlActionMetric",
    "ControlActionParams",
    "EpisodeTerminationMetric",
    "EpisodeTerminationParams",
    "EarlyStopMetric",
    "EarlyStopParams",
    "EpisodeVoltageDeviationMetric",
    "EpisodeVoltageDeviationParams",
    "EpisodeRewardMetric",
    "EpisodeRewardParams",
    "EpisodeVoltageOutOfControlMetric",
    "EpisodeVoltageOutOfControlParams",
    "EpisodeLowerVoltageViolationMetric",
    "EpisodeLowerVoltageViolationParams",
    "EpisodeUpperVoltageViolationMetric",
    "EpisodeUpperVoltageViolationParams",
    "EpisodeControllableRatioMetric",
    "EpisodeControllableRatioParams",
    "EpisodeAverageVoltageMetric",
    "EpisodeAverageVoltageParams",
    "EpisodeMaxVoltageDropDeviationMetric",
    "EpisodeMaxVoltageDropDeviationParams",
    "EpisodeMaxVoltageRiseDeviationMetric",
    "EpisodeMaxVoltageRiseDeviationParams",
    "EpisodeLineLossMetric",
    "EpisodeLineLossParams",
    "EpisodeQLossMetric",
    "EpisodeQLossParams",
    "EpisodeDestroyMetric",
    "EpisodeDestroyParams",
]

