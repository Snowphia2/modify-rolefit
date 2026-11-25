"""
MultiWalker 专用 Metric 基类

提供 MultiWalker 环境的专用类型注解和基类，避免在每个 metric 中重复定义。
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetric,
    StepTransition,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


@dataclass
class MultiWalkerStepTransition(StepTransition):
    """
    MultiWalker 专用的 StepTransition

    继承 StepTransition，但将 env 字段类型特化为 MMARLMultiWalkerEnv，
    提供更强的类型注解和 IDE 支持。
    """

    env: "MMARLMultiWalkerEnv"  # type: ignore[assignment]


class MultiWalkerBaseMetric(BaseMetric):
    """
    MultiWalker 专用 Metric 基类

    所有需要访问 MultiWalker 环境特定属性的 Metric 都应继承此类。
    提供正确的类型注解，避免在每个子类中重复定义。
    """

    @abstractmethod
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:  # type: ignore[override]
        """
        每个 step 结束时调用，提取并返回一个数据值

        子类必须实现此方法以实现具体的统计逻辑。
        此方法接收 MultiWalkerStepTransition，提供完整的类型支持。

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: 要统计的数据值，或 None 跳过本次记录
        """
        pass
