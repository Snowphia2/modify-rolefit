"""
PackageYVelocityTSMetric：包裹 y 方向速度时序 Metric

从 root_env.package.linearVelocity.y 提取 y 方向速度，按 step 存储用于时序分析。
用于评估包裹的垂直动态响应。
"""

from dataclasses import dataclass
from typing import Any

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    StatisticsConfig,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.time_series_base_metric import (
    MultiWalkerTimeSeriesMetric,
    MultiWalkerTimeSeriesParams,
    MultiWalkerStepTransition,
)


@dataclass
class PackageYVelocityTSParams(MultiWalkerTimeSeriesParams):
    """
    PackageYVelocityTSMetric 参数配置
    """

    pass


class PackageYVelocityTSMetric(MultiWalkerTimeSeriesMetric):
    """
    PackageYVelocityTSMetric：包裹 y 方向速度时序

    从 root_env.package.linearVelocity.y 获取 y 方向速度（m/s），
    按 step 存储用于时序分析和垂直动态响应评估。

    物理意义：
    - y 速度接近 0：垂直方向稳定，没有上下运动
    - y 速度波动：系统处于暂态，包裹在垂直方向振动
    - 比 y 坐标更敏感，能更快反映动态变化
    - 可用于辅助判断稳态（结合角速度）
    """

    def __init__(
        self,
        params: PackageYVelocityTSParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "package_y_velocity_ts",
    ) -> None:
        """
        初始化 PackageYVelocityTSMetric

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
        从 env.root_env 中提取 package.linearVelocity.y

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: y 方向速度值（m/s，绝对值），如果无法获取则返回 None
        """
        root_env = transition.env.root_env
        package = root_env.package

        # 检查 package 和 linearVelocity 属性是否存在
        if package is None or not hasattr(package, "linearVelocity"):
            return None

        linear_velocity = package.linearVelocity
        if linear_velocity is None or not hasattr(linear_velocity, "y"):
            return None

        # root_env.package.linearVelocity.y 是米/秒
        y_velocity = float(linear_velocity.y)

        # 返回绝对值，因为速度可能为负（向上/向下）
        return y_velocity

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时不做特殊处理

        :param episode_stats: 包含 episode 统计信息的字典
        """
        pass
