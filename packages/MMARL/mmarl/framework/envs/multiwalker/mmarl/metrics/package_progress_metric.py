"""
PackageProgressMetric：统计包裹前进距离

直接从 root_env 中提取 package.position.x，统计包裹在 x 方向的前进距离。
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
class PackageProgressParams(BaseMetricParams):
    """
    PackageProgressMetric 参数配置
    """

    pass


class PackageProgressMetric(MultiWalkerBaseMetric):
    """
    PackageProgressMetric：统计包裹前进距离

    直接从 root_env.package.position.x 获取包裹在 x 方向的位置，
    用于评估运输进度。
    """

    def __init__(
        self,
        params: PackageProgressParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "package_x",
    ) -> None:
        """
        初始化 PackageProgressMetric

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
                    "sum",
                ]
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        从 env.root_env 中直接获取 package_x

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: package_x 值，如果无法获取则返回 None
        """
        # env 类型为 MMARLMultiWalkerEnv，root_env 由类型系统保证存在
        root_env = transition.env.root_env
        package = root_env.package

        # 检查 package 和 position 属性是否存在（运行时检查）
        if package is None or not hasattr(package, "position"):
            return None

        position = package.position
        if position is None or not hasattr(position, "x"):
            return None

        return float(position.x)

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时不做特殊处理

        :param episode_stats: 包含 episode 统计信息的字典
        """
        pass
