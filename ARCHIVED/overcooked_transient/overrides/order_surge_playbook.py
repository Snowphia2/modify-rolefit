"""
订单激增 Playbook：管理订单激增的触发时机和持续时间

参考 MAPDN 的 LoadAddGridPlaybook 结构：
- 基于 episode 步数控制触发（min_trigger_step）
- 扰动持续时间（disturbance_duration）
- 随机触发概率（trigger_prob）
"""

import random
from typing import Any, TYPE_CHECKING
from dataclasses import dataclass

from mmarl.framework.core.env.playbooks import BasePlaybookParams
from mmarl.framework.core.env.events import EventSpec
from mmarl.framework.envs.overcooked.mmarl.playbooks.base_playbook import (
    OvercookedBasePlaybook,
)
from .order_surge_event import OrderSurgeEvent, OrderSurgeParams
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.overcooked.mmarl.mmarl_overcooked_env import (
        MMARLOvercookedEnv,
    )


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class OrderSurgePlaybookParams(BasePlaybookParams):
    """
    订单激增 Playbook 参数

    :param min_trigger_step: 扰动最早触发步数（默认 50，episode 共 400 步）
    :param disturbance_duration: 扰动持续时间（默认 100 步，确保在 episode 结束前恢复）
    :param trigger_prob: 每 step 触发概率（默认 0.004，1000 步内约 1-2 次）
    :param bonus_order_count: 额外奖励订单数量
    :param order_bonus_multiplier: 奖励倍数
    :param available_recipes: 可选订单列表（None 表示使用所有可用订单）
    """

    min_trigger_step: int = 50  # 最早触发步数（episode 共 400 步）
    disturbance_duration: int = 100  # 扰动持续时间（确保在 episode 结束前恢复）
    trigger_prob: float = 0.004  # 每 step 触发概率（1000 步内约 1-2 次）
    bonus_order_count: int = 2
    order_bonus_multiplier: float = 2.0
    available_recipes: list[dict[str, Any]] | None = None


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class OrderSurgePlaybook(OvercookedBasePlaybook):
    """
    订单激增 Playbook：训练用

    特性：
    - 基于 episode 步数控制触发时机
    - 随机触发概率
    - 自动恢复机制

    设计：
    - on_reset: 重置状态
    - before_step: 检查是否需要触发或恢复订单激增
    """

    def __init__(
        self, name: str, params: OrderSurgePlaybookParams | None = None
    ) -> None:
        if params is None:
            params = OrderSurgePlaybookParams()
        super().__init__(name, params=params)

        # 当前扰动状态
        self._is_disturbed: bool = False
        self._trigger_step: int = -1
        self._restore_step: int = -1

        # 创建 OrderSurgeEvent 实例
        self._order_surge_event = OrderSurgeEvent(
            params=OrderSurgeParams(
                bonus_order_count=params.bonus_order_count,
                order_bonus_multiplier=params.order_bonus_multiplier,
                available_recipes=params.available_recipes,
            )
        )

    def get_events(self) -> list["EventSpec"]:
        """订单激增在 before_step 中动态应用"""
        return []

    def on_reset(self, env: "MMARLOvercookedEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时重置状态"""
        self._is_disturbed = False
        self._trigger_step = -1
        self._restore_step = -1

        # 确保恢复原始订单配置
        self._order_surge_event.on_recover(env, ctx)

    def before_step(
        self,
        env: "MMARLOvercookedEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """Step 前检查是否需要触发或恢复订单激增"""
        current_step = ctx.get("step", 0)
        params = self.params
        assert isinstance(params, OrderSurgePlaybookParams)

        # ════════════════════════════════════════════════════════════════
        # 检查是否需要恢复
        # ════════════════════════════════════════════════════════════════
        if self._is_disturbed and current_step >= self._restore_step:
            self._order_surge_event.on_recover(env, ctx)
            self._is_disturbed = False
            logger.info(
                "[OrderSurgePlaybook] Step %d: 恢复原始订单配置",
                current_step,
            )
            return

        # ════════════════════════════════════════════════════════════════
        # 检查是否需要触发
        # ════════════════════════════════════════════════════════════════
        if (
            not self._is_disturbed
            and current_step >= params.min_trigger_step
            and random.random() < params.trigger_prob
        ):
            # 计算恢复步数
            self._trigger_step = current_step
            self._restore_step = current_step + params.disturbance_duration

            # 触发订单激增
            self._order_surge_event.on_trigger(env, ctx)
            self._is_disturbed = True

            logger.info(
                "[OrderSurgePlaybook] Step %d: 触发订单激增，将在 Step %d 恢复",
                current_step,
                self._restore_step,
            )


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "OrderSurgePlaybook",
    "OrderSurgePlaybookParams",
]
