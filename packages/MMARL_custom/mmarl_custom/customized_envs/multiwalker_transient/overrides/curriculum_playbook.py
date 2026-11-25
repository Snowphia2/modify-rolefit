"""
课程学习 Playbook：多阶段扰动策略（重构版）

根据全局训练步数，分阶段引入不同扰动事件。

设计原则：
- 基于全局步数（estimated_global_step）进行阶段切换
- 每个阶段可配置不同的扰动类型和触发概率
- 支持随机尺度选择（L/S/NL/NS）
- 直接操作 root_env，无需创建 Event 实例

改进（Code Review 修复）：
- ✅ 使用 logger 替代 print
- ✅ 记录初始密度（避免 magic number）
- ✅ 重构触发逻辑（Strategy 模式）
- ✅ 添加边界条件检查
- ✅ 使用 EventType 枚举
"""

import random
from typing import Any, TYPE_CHECKING, cast, Callable
from dataclasses import dataclass, field
from enum import Enum

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


# ════════════════════════════════════════════════════════════════
# 枚举定义
# ════════════════════════════════════════════════════════════════


class EventType(Enum):
    """事件类型枚举"""

    WEIGHT_CHANGE = "weight_change"
    OUTAGE = "outage"


class WeightScale(Enum):
    """包裹重量变化尺度"""

    LARGE = "L"  # 2.0x
    SMALL = "S"  # 0.5x
    NEGATIVE_LARGE = "NL"  # 1.5x
    NEGATIVE_SMALL = "NS"  # 0.8x


# 尺度 → 重量倍数映射
WEIGHT_SCALE_MAP = {
    WeightScale.LARGE: 2.0,
    WeightScale.SMALL: 0.5,
    WeightScale.NEGATIVE_LARGE: 1.5,
    WeightScale.NEGATIVE_SMALL: 0.8,
}


class OutageScale(Enum):
    """Walker Outage 尺度"""

    LARGE = "L"  # 完全失效（1.0 = 100% 降额）
    SMALL = "S"  # 轻微降额（0.2 = 20% 降额）
    NEGATIVE_LARGE = "NL"  # 中度降额（0.5 = 50% 降额）
    NEGATIVE_SMALL = "NS"  # 重度降额（0.8 = 80% 降额）


# 尺度 → motor_reduction_factor 映射
OUTAGE_SCALE_MAP = {
    OutageScale.LARGE: 1.0,  # 完全失效
    OutageScale.SMALL: 0.2,  # 轻微降额
    OutageScale.NEGATIVE_LARGE: 0.5,  # 中度降额
    OutageScale.NEGATIVE_SMALL: 0.8,  # 重度降额
}


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class CurriculumStageParams:
    """单个课程学习阶段的参数"""

    start_step: int  # 阶段开始步数（全局步数）
    end_step: int  # 阶段结束步数（全局步数）
    event_type: EventType  # 事件类型枚举
    trigger_prob: float = 0.05  # 每 step 触发概率（默认 5%）


@dataclass
class CurriculumPlaybookParams(BasePlaybookParams):
    """
    课程学习 Playbook 参数

    :param stages: 课程学习阶段列表
    :param weight_scales: 包裹重量变化的可选尺度（默认 L/S/NL/NS）
    :param outage_scales: Outage 的可选尺度（默认 L/S/NL/NS）
    """

    stages: list[CurriculumStageParams] = field(default_factory=list)
    weight_scales: list[WeightScale] = field(default_factory=lambda: list(WeightScale))
    outage_scales: list[OutageScale] = field(default_factory=lambda: list(OutageScale))


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class CurriculumPlaybook(MultiWalkerBasePlaybook):
    """
    课程学习 Playbook：多阶段扰动策略（重构版）

    根据全局训练步数，分阶段引入不同扰动事件：
    - 阶段 1 (0-20M)：无扰动
    - 阶段 2 (20M-30M)：PackageWeightChange 扰动
    - 阶段 3 (30M-40M)：WalkerOutage 扰动

    设计亮点：
    - 基于 estimated_global_step 进行阶段切换
    - 随机选择尺度（L/S/NL/NS）
    - 直接操作 root_env，无需 Event 实例
    - 记录初始密度，避免 magic number
    - 使用 Strategy 模式消除重复逻辑
    """

    def __init__(self, name: str, params: CurriculumPlaybookParams | None = None):
        super().__init__(name, params)
        # 记录初始质量（用于倍率计算）
        self._initial_package_mass: float | None = None

        # 事件处理器映射（Strategy 模式）
        self._event_handlers: dict[EventType, Callable] = {
            EventType.WEIGHT_CHANGE: self._trigger_weight_change,
            EventType.OUTAGE: self._trigger_outage,
        }

    def get_events(self) -> list["EventSpec"]:
        """
        课程学习 playbook 不包含预定义的 events，
        而是在 after_step 中实时根据全局步数触发扰动。

        :return: EventSpec 列表（空列表）
        """
        return []

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """
        在 reset 时记录初始质量

        :param env: MultiWalker 环境实例
        :param ctx: 上下文信息
        """
        if not hasattr(env, "root_env") or env.root_env is None:
            return

        root_env = env.root_env
        if hasattr(root_env, "package") and root_env.package is not None:
            self._initial_package_mass = root_env.package.mass
            logger.debug("记录初始包裹质量: %.2f", self._initial_package_mass)

    def after_step(
        self,
        env: "MMARLMultiWalkerEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        Step 后检查全局步数，根据阶段触发不同扰动

        :param env: MultiWalker 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息，包含 step 和 estimated_global_step
        """
        global_step = ctx.get("estimated_global_step", 0)
        p = cast(CurriculumPlaybookParams, self.params)

        # 查找当前阶段
        current_stage = self._find_stage(global_step, p.stages)
        if current_stage is None:
            return

        # 概率检查
        if random.random() >= current_stage.trigger_prob:
            return

        # 根据事件类型分发（Strategy 模式）
        handler = self._event_handlers.get(current_stage.event_type)
        if handler:
            handler(env, current_stage, ctx)
        else:
            logger.warning("未知的事件类型: %s", current_stage.event_type)

    def _find_stage(
        self,
        global_step: int,
        stages: list[CurriculumStageParams],
    ) -> CurriculumStageParams | None:
        """
        查找当前阶段

        :param global_step: 全局步数
        :param stages: 阶段列表
        :return: 当前阶段，如果不在任何阶段则返回 None
        """
        for stage in stages:
            if stage.start_step <= global_step < stage.end_step:
                return stage
        return None

    def _trigger_weight_change(
        self,
        env: "MMARLMultiWalkerEnv",
        stage: CurriculumStageParams,
        ctx: dict[str, Any],
    ) -> None:
        """
        触发重量变化扰动

        :param env: 环境实例
        :param stage: 当前阶段参数
        :param ctx: 上下文信息
        """
        p = cast(CurriculumPlaybookParams, self.params)
        scale = random.choice(p.weight_scales)
        new_weight_ratio = WEIGHT_SCALE_MAP[scale]

        logger.info(
            "[CurriculumPlaybook] 全局步数 %d, Episode步数 %d, 触发 WeightChange: %s (%.1fx)",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            scale.value,
            new_weight_ratio,
        )

        self._apply_weight_change(env.root_env, new_weight_ratio)

    def _trigger_outage(
        self,
        env: "MMARLMultiWalkerEnv",
        stage: CurriculumStageParams,
        ctx: dict[str, Any],
    ) -> None:
        """
        触发 Outage 扰动

        :param env: 环境实例
        :param stage: 当前阶段参数
        :param ctx: 上下文信息
        """
        # 边界条件检查
        root_env = env.root_env
        if not hasattr(root_env, "n_walkers") or root_env.n_walkers == 0:
            logger.warning("n_walkers 为 0，跳过 outage 触发")
            return

        p = cast(CurriculumPlaybookParams, self.params)
        scale = random.choice(p.outage_scales)
        motor_reduction = OUTAGE_SCALE_MAP[scale]
        walker_idx = random.randint(0, root_env.n_walkers - 1)

        logger.info(
            "[CurriculumPlaybook] 全局步数 %d, Episode步数 %d, 触发 Outage: Walker%d, %s (%.1f)",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            walker_idx,
            scale.value,
            motor_reduction,
        )

        self._apply_outage(env.root_env, walker_idx, motor_reduction)

    def _apply_weight_change(self, root_env: Any, new_weight_ratio: float) -> None:
        """
        修改包裹重量

        :param root_env: 底层环境实例
        :param new_weight_ratio: 新的重量倍数
        """
        # 边界条件检查
        if root_env is None:
            logger.warning("root_env 为 None，跳过重量变化")
            return

        if not hasattr(root_env, "package") or root_env.package is None:
            logger.warning("package 未初始化，跳过重量变化")
            return

        # 使用记录的初始质量（避免 magic number）
        DEFAULT_PACKAGE_MASS = 4.57
        if self._initial_package_mass is None:
            logger.warning(
                "未记录初始质量，使用默认值 %.2f "
                "（可能不准确，请检查 on_reset 是否被调用）",
                DEFAULT_PACKAGE_MASS,
            )
            self._initial_package_mass = DEFAULT_PACKAGE_MASS

        # 更新状态变量（用于 observation）
        from .mw_transient_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.package_weight = new_weight_ratio  # type: ignore[attr-defined]

        # 更新物理质量（直接修改 package.mass）
        root_env.package.mass = self._initial_package_mass * new_weight_ratio

    def _apply_outage(
        self, root_env: Any, walker_idx: int, motor_reduction: float
    ) -> None:
        """
        应用 Walker Outage

        :param root_env: 底层环境实例
        :param walker_idx: Walker 索引
        :param motor_reduction: Motor 降额因子（0.0 = 无影响，1.0 = 完全失效）
        """
        if root_env is None:
            logger.warning("root_env 为 None，跳过 outage")
            return

        # 检查是否是自定义的 MultiWalkerEnv（带 outage_status 属性）
        from .mw_transient_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            # 更新 outage 状态
            root_env.outage_status[walker_idx] = True  # type: ignore[attr-defined]
            root_env.outage_reduction[walker_idx] = motor_reduction  # type: ignore[attr-defined]
