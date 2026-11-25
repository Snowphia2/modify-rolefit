"""
PackageAngleMetric：统计包裹角度

直接从 root_env 中提取 package.angle，统计包裹的倾斜角度。
"""

from dataclasses import dataclass
from typing import Any

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetricParams,
    StatisticsConfig,
)

from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
    MultiWalkerBaseMetric,
    MultiWalkerStepTransition,
)


@dataclass
class PackageAngleParams(BaseMetricParams):
    """
    PackageAngleMetric 参数配置
    """

    pass


class PackageAngleMetric(MultiWalkerBaseMetric):
    """
    PackageAngleMetric：统计包裹角度

    直接从 root_env.package.angle 获取包裹倾斜角度（弧度制，转换为度数），
    用于评估运输稳定性。
    """

    def __init__(
        self,
        params: PackageAngleParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "package_angle",
    ) -> None:
        """
        初始化 PackageAngleMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        # 如果没有提供统计配置，使用默认配置
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=[
                    "cnt",
                    "avg",
                    "std",
                    "var",
                    "sum",
                    "freq_larger_than",
                    "freq_larger_than_percentage",
                ],
                freq_larger_than_args={"start_at": 0, "end_at": 10, "step": 0.5},
                freq_larger_than_percentage_args={
                    "start_at": 0,
                    "end_at": 10,
                    "step": 0.5,
                },
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        从 env.root_env 中直接获取 package_angle

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: package_angle 值（度数，绝对值），如果无法获取则返回 None
        """
        # env 类型为 MMARLMultiWalkerEnv，root_env 由类型系统保证存在
        root_env = transition.env.root_env
        package = root_env.package

        # 检查 package 和 angle 属性是否存在（运行时检查）
        if package is None or not hasattr(package, "angle"):
            return None

        # root_env.package.angle 是弧度制，转换为度数
        # 参考 multiwalker_interface.py:125-126 的转换方式
        angle_rad = float(package.angle)
        angle_deg = angle_rad / 3.14 * 180

        # 返回绝对值，因为角度可能为负
        return angle_deg

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时不做特殊处理

        :param episode_stats: 包含 episode 统计信息的字典
        """
        pass
