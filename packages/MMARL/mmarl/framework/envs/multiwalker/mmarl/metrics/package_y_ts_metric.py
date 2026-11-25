"""
PackageYTSMetric：包裹 y 坐标时序 Metric

从 root_env.package.position.y 提取 y 坐标，按 step 存储用于时序分析。
用于评估包裹的垂直位置稳定性。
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
class PackageYTSParams(MultiWalkerTimeSeriesParams):
    """
    PackageYTSMetric 参数配置
    """

    pass


class PackageYTSMetric(MultiWalkerTimeSeriesMetric):
    """
    PackageYTSMetric：包裹 y 坐标时序

    从 root_env.package.position.y 获取 y 坐标（米），
    按 step 存储用于时序分析和垂直位置稳定性评估。

    物理意义：
    - y 坐标稳定：包裹垂直位置稳定，没有上下波动
    - y 坐标波动：系统处于暂态，包裹在垂直方向振动
    - 可用于辅助判断稳态（结合角速度）
    """

    def __init__(
        self,
        params: PackageYTSParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "package_y_ts",
    ) -> None:
        """
        初始化 PackageYTSMetric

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
        从 env.root_env 中提取 package.position.y

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: y 坐标值（米），如果无法获取则返回 None
        """
        root_env = transition.env.root_env
        package = root_env.package

        # 检查 package 和 position 属性是否存在
        if package is None or not hasattr(package, "position"):
            return None

        position = package.position
        if position is None or not hasattr(position, "y"):
            return None

        # root_env.package.position.y 是米
        y_coord = float(position.y)

        return y_coord

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时不做特殊处理

        :param episode_stats: 包含 episode 统计信息的字典
        """
        pass
