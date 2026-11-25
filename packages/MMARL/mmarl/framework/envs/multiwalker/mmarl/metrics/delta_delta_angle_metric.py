"""
DeltaDeltaAngleMetric：统计角度变化的二阶导数（delta_delta_angle）

计算相邻帧之间 delta_angle 的变化量，用于评估角度变化率的变化剧烈程度。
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
class DeltaDeltaAngleParams(BaseMetricParams):
    """
    DeltaDeltaAngleMetric 参数配置
    """

    pass


class DeltaDeltaAngleMetric(MultiWalkerBaseMetric):
    """
    DeltaDeltaAngleMetric：统计角度变化的二阶导数（绝对值）

    计算相邻帧之间 delta_angle 的差值的绝对值（abs(delta_delta_angle)），
    用于评估运输过程中角度变化率的变化剧烈程度。
    只关注变化幅度，不区分正负方向。
    """

    def __init__(
        self,
        params: DeltaDeltaAngleParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "delta_delta_angle",
    ) -> None:
        """
        初始化 DeltaDeltaAngleMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        # 如果没有提供统计配置，使用默认配置
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["avg", "std", "var", "sum", "freq_larger_than"],
                freq_larger_than_args={"start_at": 0, "end_at": 1, "step": 0.1},
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )
        # 记录上一帧的角度，用于计算 delta_angle
        self._last_angle: float | None = None
        # 记录上一帧的 delta_angle，用于计算 delta_delta_angle
        self._last_delta_angle: float | None = None

    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """
        计算当前帧与上一帧的 delta_angle 差值

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: delta_delta_angle 值，如果无法获取或为前两帧则返回 None
        """
        # env 类型为 MMARLMultiWalkerEnv，root_env 由类型系统保证存在
        root_env = transition.env.root_env
        package = root_env.package

        # 检查 package 和 angle 属性是否存在（运行时检查）
        if package is None or not hasattr(package, "angle"):
            return None

        # root_env.package.angle 是弧度制，转换为度数
        angle_rad = float(package.angle)
        current_angle = angle_rad / 3.14 * 180

        # 如果是第一帧，记录角度但不返回差值
        if self._last_angle is None:
            self._last_angle = current_angle
            return None

        # 计算当前帧的 delta_angle
        delta_angle = abs(current_angle - self._last_angle)
        self._last_angle = current_angle

        # 如果是第二帧，记录 delta_angle 但不返回 delta_delta_angle
        if self._last_delta_angle is None:
            self._last_delta_angle = delta_angle
            return None

        # 计算 delta_delta_angle 的绝对值（只关注变化幅度，不区分正负方向）
        delta_delta_angle = abs(delta_angle - self._last_delta_angle)
        self._last_delta_angle = delta_angle

        return delta_delta_angle

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时重置内部状态

        :param episode_stats: 包含 episode 统计信息的字典
        """
        self._last_angle = None
        self._last_delta_angle = None

    def reset(self) -> None:
        """
        重置内部状态

        清空存储的原始数据和内部状态。
        """
        super().reset()
        self._last_angle = None
        self._last_delta_angle = None