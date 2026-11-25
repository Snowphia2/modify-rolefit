"""
GroupedPackageAngleMetric：支持按 rank 分组的包裹角度统计

.. deprecated:: 2026-01-14
    此类已废弃。请使用通用分组功能：
    
    .. code-block:: python
    
        MetricSpec(
            name="package_angle",
            impl_id="multiwalker.package_angle",
            grouped_params=RankGroupedMetricParams(
                groups=[...],
                include_overall=True,
            ),
        )
    
    这样可以让任意 Metric 都支持分组功能，无需为每个 Metric 创建专门的 Grouped 版本。

继承 RankGroupedMetric 和 MultiWalkerBaseMetric，支持按 rank 分组统计包裹角度。
用于区分不同负载组（如 Load_add_small vs Load_add_large）的表现。
"""

import warnings
from dataclasses import dataclass
from typing import Any

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    RankGroupedMetricParams,
    StatisticsConfig,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
    MultiWalkerBaseMetric,
    MultiWalkerStepTransition,
)
from mmarl.framework.core.env.plugins.core.metrics.base_metric import RankGroupedMetric


@dataclass
class GroupedPackageAngleParams(RankGroupedMetricParams):
    """
    GroupedPackageAngleMetric 参数配置

    继承 RankGroupedMetricParams，添加分组配置。
    """

    pass


class GroupedPackageAngleMetric(RankGroupedMetric, MultiWalkerBaseMetric):
    """
    GroupedPackageAngleMetric：支持按 rank 分组的包裹角度统计

    .. deprecated:: 2026-01-14
        此类已废弃。请使用通用分组功能：
        
        .. code-block:: python
        
            MetricSpec(
                name="package_angle",
                impl_id="multiwalker.package_angle",
                grouped_params=RankGroupedMetricParams(
                    groups=[
                        RankGroup(name="small", ranks=[0, 1, 2, 3, 4]),
                        RankGroup(name="large", ranks=[6, 7, 8, 9]),
                    ],
                    include_overall=True,
                ),
            )

    直接从 root_env.package.angle 获取包裹倾斜角度（弧度制，转换为度数），
    并根据 rank 分组统计，用于评估不同负载下的运输稳定性。

    输出示例：
        package_angle_small_avg: 3.2
        package_angle_small_cnt: 5000
        package_angle_small > 0: 5000
        package_angle_small > 5: 2000
        package_angle_large_avg: 7.8
        package_angle_large_cnt: 4000
        package_angle_large > 0: 4000
        package_angle_large > 5: 3500
    """

    def __init__(
        self,
        params: GroupedPackageAngleParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "package_angle",
    ) -> None:
        """
        初始化 GroupedPackageAngleMetric

        :param params: 分组参数配置（必须提供）
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        warnings.warn(
            "GroupedPackageAngleMetric is deprecated. "
            "Use MetricSpec with grouped_params instead. "
            "Example: MetricSpec(name='package_angle', impl_id='multiwalker.package_angle', "
            "grouped_params=RankGroupedMetricParams(groups=[...], include_overall=True))",
            DeprecationWarning,
            stacklevel=2,
        )
        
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
                freq_larger_than_percentage_args={"start_at": 0, "end_at": 10, "step": 0.5},
            )

        # 调用 RankGroupedMetric 的初始化
        RankGroupedMetric.__init__(
            self,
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
        return abs(angle_deg)

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时不做特殊处理

        :param episode_stats: 包含 episode 统计信息的字典
        """
        pass
