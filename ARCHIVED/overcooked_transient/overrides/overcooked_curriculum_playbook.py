"""
Overcooked 课程学习 Playbook：训练用

完整复刻 MAPDN 的课程学习机制，适配 Overcooked 环境：
- 使用 OrderSurgeEvent 进行订单激增扰动
- 基于全局步数（estimated_global_step）进行阶段切换
- 基于 episode 步数控制扰动触发时机和持续时间

扰动控制逻辑：
- min_trigger_step: 扰动最早触发步数（默认 50，episode 共 400 步）
- disturbance_duration: 扰动持续时间（默认 100 步，确保在 episode 结束前恢复）
- trigger_prob: 每步触发概率（默认 0.004，1000 步内约 1-2 次）
"""

import random
from typing import Any, TYPE_CHECKING, cast
from dataclasses import dataclass, field
from enum import Enum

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
# 枚举定义
# ════════════════════════════════════════════════════════════════


class OvercookedEventType(Enum):
    """Overcooked 事件类型枚举"""

    ORDER_SURGE = "order_surge"


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class OvercookedStageParams:
    """单个课程学习阶段的参数"""

    start_step: int  # 阶段开始步数（全局步数）
    end_step: int  # 阶段结束步数（全局步数）
    event_type: OvercookedEventType  # 事件类型枚举
    trigger_prob: float = 0.004  # 每 step 触发概率（1000 步内约 1-2 次）
    # per-stage 订单激增参数（仅 ORDER_SURGE 有效）
    bonus_order_count_min: int | None = None  # None 表示使用全局默认值
    bonus_order_count_max: int | None = None  # None 表示使用全局默认值
    order_bonus_multiplier: float | None = None  # None 表示使用全局默认值
    available_recipes: list[dict[str, Any]] | None = None  # None 表示使用所有可用订单


@dataclass
class OvercookedCurriculumParams(BasePlaybookParams):
    """
    Overcooked 课程学习 Playbook 参数

    :param stages: 课程学习阶段列表
    :param min_trigger_step: 扰动最早触发步数（默认 50，episode 共 400 步）
    :param disturbance_duration: 扰动持续时间（默认 100 步，确保在 episode 结束前恢复）
    :param bonus_order_count_min: 订单数量最小值（默认 1）
    :param bonus_order_count_max: 订单数量最大值（默认 3）
    :param order_bonus_multiplier: 奖励倍数（默认 2.0）
    :param available_recipes: 可选订单列表（None 表示使用所有可用订单）
    """

    stages: list[OvercookedStageParams] = field(default_factory=list)
    min_trigger_step: int = 50  # 最早触发步数（episode 共 400 步）
    disturbance_duration: int = 100  # 扰动持续时间（确保在 episode 结束前恢复）
    bonus_order_count_min: int = 1
    bonus_order_count_max: int = 3
    order_bonus_multiplier: float = 2.0
    available_recipes: list[dict[str, Any]] | None = None


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class OvercookedCurriculumPlaybook(OvercookedBasePlaybook):
    """
    Overcooked 课程学习 Playbook：训练用

    特性：
    - 基于全局步数进行阶段切换
    - 使用 OrderSurgeEvent 进行订单激增扰动
    - 随机采样订单数量和奖励倍数

    扰动控制逻辑：
    - step >= min_trigger_step 才开始考虑触发
    - 每次触发后维持 disturbance_duration 步
    - 维持期间不会触发新扰动
    - 维持结束后自动恢复正常状态
    """

    def __init__(
        self, name: str, params: OvercookedCurriculumParams | None = None
    ) -> None:
        super().__init__(name, params)

        # ════════════════════════════════════════════════════════════════
        # 扰动状态跟踪（per-episode）
        # ════════════════════════════════════════════════════════════════
        self._disturbance_active: bool = False
        self._disturbance_start_step: int | None = None
        self._disturbance_type: OvercookedEventType | None = None
        self._current_order_surge_event: OrderSurgeEvent | None = None

    def get_events(self) -> list["EventSpec"]:
        """课程学习 playbook 不包含预定义的 events"""
        return []

    def on_reset(self, env: "MMARLOvercookedEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时重置扰动状态"""
        # ════════════════════════════════════════════════════════════════
        # 重置扰动状态
        # ════════════════════════════════════════════════════════════════
        self._disturbance_active = False
        self._disturbance_start_step = None
        self._disturbance_type = None
        self._current_order_surge_event = None

        # 确保恢复原始订单配置
        if self._current_order_surge_event is not None:
            self._current_order_surge_event.on_recover(env, ctx)

    def after_step(
        self,
        env: "MMARLOvercookedEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        Step 后处理扰动逻辑

        逻辑流程：
        1. 如果扰动激活中 → 检查是否需要恢复
        2. 如果扰动未激活 → 检查是否需要触发
        """
        episode_step = ctx.get("step", 0)
        global_step = ctx.get("estimated_global_step", 0)
        p = cast(OvercookedCurriculumParams, self.params)

        # ════════════════════════════════════════════════════════════════
        # 扰动激活中：检查是否需要恢复
        # ════════════════════════════════════════════════════════════════
        if self._disturbance_active:
            assert self._disturbance_start_step is not None
            elapsed = episode_step - self._disturbance_start_step

            if elapsed >= p.disturbance_duration:
                self._restore_normal_state(env, ctx)
            return  # 激活期间不触发新扰动

        # ════════════════════════════════════════════════════════════════
        # 扰动未激活：检查是否需要触发
        # ════════════════════════════════════════════════════════════════
        if episode_step < p.min_trigger_step:
            return  # 未达到最小触发步数

        # 查找当前课程阶段
        current_stage = self._find_stage(global_step, p.stages)
        if current_stage is None:
            return  # 不在任何课程学习阶段（阶段 1：0-500k 无扰动）

        # 概率检查
        if random.random() >= current_stage.trigger_prob:
            return

        # 触发扰动
        self._disturbance_active = True
        self._disturbance_start_step = episode_step
        self._disturbance_type = current_stage.event_type

        if current_stage.event_type == OvercookedEventType.ORDER_SURGE:
            self._trigger_order_surge(env, ctx, p, current_stage)

    def _restore_normal_state(
        self, env: "MMARLOvercookedEnv", ctx: dict[str, Any]
    ) -> None:
        """恢复正常状态"""
        logger.info(
            "[OvercookedCurriculum] Episode步数 %d, 扰动持续结束, 恢复正常状态",
            ctx.get("step", 0),
        )

        if self._disturbance_type == OvercookedEventType.ORDER_SURGE:
            if self._current_order_surge_event is not None:
                self._current_order_surge_event.on_recover(env, ctx)

        # 重置状态
        self._disturbance_active = False
        self._disturbance_start_step = None
        self._disturbance_type = None
        self._current_order_surge_event = None

    def _find_stage(
        self,
        global_step: int,
        stages: list[OvercookedStageParams],
    ) -> OvercookedStageParams | None:
        """查找当前阶段"""
        for stage in stages:
            if stage.start_step <= global_step < stage.end_step:
                return stage
        return None

    def _trigger_order_surge(
        self,
        env: "MMARLOvercookedEnv",
        ctx: dict[str, Any],
        params: OvercookedCurriculumParams,
        current_stage: OvercookedStageParams,
    ) -> None:
        """触发订单激增扰动"""
        # 优先使用 stage 配置，否则使用全局配置
        bonus_order_count_min = (
            current_stage.bonus_order_count_min
            if current_stage.bonus_order_count_min is not None
            else params.bonus_order_count_min
        )
        bonus_order_count_max = (
            current_stage.bonus_order_count_max
            if current_stage.bonus_order_count_max is not None
            else params.bonus_order_count_max
        )
        order_bonus_multiplier = (
            current_stage.order_bonus_multiplier
            if current_stage.order_bonus_multiplier is not None
            else params.order_bonus_multiplier
        )
        available_recipes = (
            current_stage.available_recipes
            if current_stage.available_recipes is not None
            else params.available_recipes
        )

        # 均匀随机采样订单数量 [bonus_order_count_min, bonus_order_count_max]
        bonus_order_count = random.randint(
            bonus_order_count_min, bonus_order_count_max
        )

        logger.info(
            "[OvercookedCurriculum] 全局步数 %d, Episode步数 %d, "
            "触发 OrderSurge: %d 个 bonus orders (范围: %d~%d), "
            "倍数=%.2f, 持续 %d 步",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            bonus_order_count,
            bonus_order_count_min,
            bonus_order_count_max,
            order_bonus_multiplier,
            params.disturbance_duration,
        )

        # 创建并触发 OrderSurgeEvent
        self._current_order_surge_event = OrderSurgeEvent(
            params=OrderSurgeParams(
                bonus_order_count=bonus_order_count,
                order_bonus_multiplier=order_bonus_multiplier,
                available_recipes=available_recipes,
            )
        )
        self._current_order_surge_event.on_trigger(env, ctx)


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "OvercookedCurriculumPlaybook",
    "OvercookedCurriculumParams",
    "OvercookedStageParams",
    "OvercookedEventType",
]
