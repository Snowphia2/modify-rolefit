"""
SUMO 专用 Metric 基类

提供 SUMO 环境的专用类型注解和基类，避免在每个 metric 中重复定义。
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetric,
    StepTransition,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.sumo.mmarl.mmarl_sumo_env import MMARLSumoEnv


@dataclass
class SumoStepTransition(StepTransition):
    """
    SUMO 专用的 StepTransition

    继承 StepTransition，但将 env 字段类型特化为 MMARLSumoEnv，
    提供更强的类型注解和 IDE 支持。
    """

    env: "MMARLSumoEnv"  # type: ignore[assignment]


class SumoBaseMetric(BaseMetric):
    """
    SUMO 专用 Metric 基类

    所有需要访问 SUMO 环境特定属性的 Metric 都应继承此类。
    提供正确的类型注解，避免在每个子类中重复定义。
    """

    @abstractmethod
    def after_step(self, transition: SumoStepTransition) -> float | None:  # type: ignore[override]
        """
        每个 step 结束时调用，提取并返回一个数据值

        子类必须实现此方法以实现具体的统计逻辑。
        此方法接收 SumoStepTransition，提供完整的类型支持。

        :param transition: Step 转换数据结构（SUMO 专用类型）
        :return: 要统计的数据值，或 None 跳过本次记录
        """
        pass

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时调用（默认空实现）

        子类可以覆写此方法以实现 episode-level 统计。

        :param episode_stats: 包含 episode 统计信息的字典
        """
        pass

