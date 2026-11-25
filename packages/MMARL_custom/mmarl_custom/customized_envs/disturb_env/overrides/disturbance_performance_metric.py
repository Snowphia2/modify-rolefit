"""
DisturbancePerformanceMetric：记录不同扰动参数下的性能

记录每个 episode 在不同扰动参数（摩擦力、包裹质量）下的 reward 和成功率，
用于评估 policy 在不同扰动组合下的鲁棒性。
"""

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetricParams,
    StatisticsConfig,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
    MultiWalkerBaseMetric,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
        MultiWalkerStepTransition,
    )


@dataclass
class DisturbancePerformanceParams(BaseMetricParams):
    """
    DisturbancePerformanceMetric 参数配置
    """

    pass


class DisturbancePerformanceMetric(MultiWalkerBaseMetric):
    """
    DisturbancePerformanceMetric：记录扰动参数下的性能

    在 episode 结束时记录：
    - 当前测试的摩擦力
    - 当前测试的包裹质量
    - Episode reward
    - 是否成功
    """

    def __init__(
        self,
        params: DisturbancePerformanceParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "disturbance_performance",
    ) -> None:
        """
        初始化 DisturbancePerformanceMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        # 如果没有提供统计配置，使用默认配置
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg"],
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )
        # 存储每个 episode 的详细数据
        self._episode_data: list[dict[str, Any]] = []

    def after_step(self, transition: "MultiWalkerStepTransition") -> float | None:  # type: ignore[override]
        """
        Step 时不记录数据，只在 episode 结束时记录

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: None，不在此处记录数据
        """
        return None

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时记录性能数据

        :param episode_stats: 包含 episode 统计信息的字典，应包含：
            - success: 是否成功（由 MMARLEnvInterfaceWithPluginsBase 计算）
            - step: 当前步数
            - max_cycles: 最大周期数
            - any_fall: 是否有 walker fall
            - friction: 当前测试摩擦力（从 ctx 或 root_env 获取）
            - mass: 当前测试包裹质量（从 ctx 或 root_env 获取）
            - reward: Episode 总 reward
        """
        success = episode_stats.get("success", False)
        step = episode_stats.get("step")
        any_fall = episode_stats.get("any_fall", False)
        friction = episode_stats.get("friction")
        mass = episode_stats.get("mass")
        reward = episode_stats.get("reward")

        # 记录详细数据
        self._episode_data.append(
            {
                "success": success,
                "friction": friction,
                "mass": mass,
                "step": step,
                "any_fall": any_fall,
                "reward": reward,
            }
        )

    def get_episode_data(self) -> list[dict[str, Any]]:
        """
        获取所有 episode 的详细数据

        :return: episode 数据列表
        """
        return self._episode_data.copy()

    def reset(self) -> None:
        """
        重置内部状态

        清空存储的 episode 数据，用于下一轮 evaluation。
        """
        super().reset()
        self._episode_data.clear()

