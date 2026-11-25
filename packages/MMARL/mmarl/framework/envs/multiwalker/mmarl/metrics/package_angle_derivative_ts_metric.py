"""
PackageAngleDerivativeTSMetric：包裹角度二阶导时序 Metric（"dirk"）

计算角速度的变化率（角加速度），按 step 存储用于时序分析。
"""

from dataclasses import dataclass
from typing import Any
import numpy as np

from mmarl.framework.core.env.plugins.core.metrics.base_metric import StatisticsConfig
from mmarl.framework.envs.multiwalker.mmarl.metrics.time_series_base_metric import (
    MultiWalkerTimeSeriesMetric,
    MultiWalkerTimeSeriesParams,
    MultiWalkerStepTransition,
)


@dataclass
class PackageAngleDerivativeTSParams(MultiWalkerTimeSeriesParams):
    """PackageAngleDerivativeTSMetric 参数配置"""

    pass


class PackageAngleDerivativeTSMetric(MultiWalkerTimeSeriesMetric):
    """
    PackageAngleDerivativeTSMetric：包裹角度二阶导时序（"dirk"）

    计算角速度的变化率（角加速度，deg/s per step）
    = angularVelocity[t] - angularVelocity[t-1]
    """

    def __init__(
        self,
        params: PackageAngleDerivativeTSParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "package_angle_derivative_ts",
    ) -> None:
        if statistics_config is None:
            statistics_config = StatisticsConfig(choices=["avg", "std", "var", "sum"])
        super().__init__(params=params, statistics_config=statistics_config, name=name)
        self._prev_angular_velocity: float | None = None

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """计算角速度的变化率"""
        root_env = transition.env.root_env
        package = root_env.package

        if package is None or not hasattr(package, "angularVelocity"):
            return None

        # 将角速度从 rad/s 转换为 deg/s
        current_deg_s = float(np.rad2deg(package.angularVelocity))

        if self._prev_angular_velocity is None:
            self._prev_angular_velocity = current_deg_s
            return None

        derivative = current_deg_s - self._prev_angular_velocity
        self._prev_angular_velocity = current_deg_s
        return derivative

    def on_reset(self, env: Any) -> None:
        """Episode 重置时重置状态"""
        self._prev_angular_velocity = None

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        self._prev_angular_velocity = None
