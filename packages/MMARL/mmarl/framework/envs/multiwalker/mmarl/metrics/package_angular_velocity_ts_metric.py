"""
PackageAngularVelocityTSMetric：包裹角速度时序 Metric

从 root_env.package.angularVelocity 提取角速度，按 step 存储用于时序分析。
这是判断稳态的主要指标：角速度接近 0 表示系统稳定。
"""

from dataclasses import dataclass
from typing import Any
import numpy as np

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    StatisticsConfig,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.time_series_base_metric import (
    MultiWalkerTimeSeriesMetric,
    MultiWalkerTimeSeriesParams,
    MultiWalkerStepTransition,
)


@dataclass
class PackageAngularVelocityTSParams(MultiWalkerTimeSeriesParams):
    """
    PackageAngularVelocityTSMetric 参数配置
    """

    pass


class PackageAngularVelocityTSMetric(MultiWalkerTimeSeriesMetric):
    """
    PackageAngularVelocityTSMetric：包裹角速度时序

    从 root_env.package.angularVelocity 获取角速度（deg/s），
    按 step 存储用于时序分析和稳态判定。

    物理意义：
    - 角速度接近 0：系统稳定，包裹不再旋转
    - 角速度波动大：系统处于暂态，包裹在旋转
    - 这是判断稳态的主要指标
    """

    def __init__(
        self,
        params: PackageAngularVelocityTSParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "package_angular_velocity_ts",
    ) -> None:
        """
        初始化 PackageAngularVelocityTSMetric

        :param params: 参数配置
        :param statistics_config: 统计配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["avg", "std", "var", "sum"],
            )
        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        从 env.root_env 中提取 package.angularVelocity

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: 角速度值（deg/s），如果无法获取则返回 None
        """
        root_env = transition.env.root_env
        package = root_env.package

        # 检查 package 和 angularVelocity 属性是否存在
        if package is None or not hasattr(package, "angularVelocity"):
            return None

        # root_env.package.angularVelocity 是弧度/秒，转换为度/秒
        angular_velocity_deg_s = float(np.rad2deg(package.angularVelocity))

        return angular_velocity_deg_s

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时不做特殊处理

        :param episode_stats: 包含 episode 统计信息的字典
        """
        pass
