"""
PackageAngleTSMetric：包裹角度时序 Metric

从 root_env.package.angle 提取角度，按 step 存储用于时序分析。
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
class PackageAngleTSParams(MultiWalkerTimeSeriesParams):
    """PackageAngleTSMetric 参数配置"""

    pass


class PackageAngleTSMetric(MultiWalkerTimeSeriesMetric):
    """
    PackageAngleTSMetric：包裹角度时序

    从 root_env.package.angle 获取角度（度），
    按 step 存储用于时序分析。
    """

    def __init__(
        self,
        params: PackageAngleTSParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "package_angle_ts",
    ) -> None:
        if statistics_config is None:
            statistics_config = StatisticsConfig(choices=["avg", "std", "var", "sum"])
        super().__init__(params=params, statistics_config=statistics_config, name=name)

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """从 env.root_env 中提取 package.angle"""
        root_env = transition.env.root_env
        package = root_env.package

        if package is None or not hasattr(package, "angle"):
            return None

        return float(np.rad2deg(package.angle))

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        pass
