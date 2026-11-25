"""
连续课程学习 Playbook：训练用

基于 CurriculumPlaybook，但使用连续权重尺度：
- Weight: random.uniform(0.2, 2.0) 替代离散 L/S/NL/NS
- Outage: 固定 80% motor_reduction

设计原则：
- 基于全局步数（estimated_global_step）进行阶段切换
- 基于 episode 步数控制扰动触发时机和持续时间
- 直接操作 root_env，无需创建 Event 实例

扰动控制逻辑：
- min_trigger_step: 扰动最早触发步数（默认 200）
- disturbance_duration: 扰动持续时间（默认 300 步）
- trigger_prob: 每步触发概率（默认 0.004，1000 步内约 1-2 次）
"""

import random
from typing import Any, TYPE_CHECKING, cast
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


class ContinuousEventType(Enum):
    """事件类型枚举"""

    WEIGHT_CHANGE = "weight_change"
    OUTAGE = "outage"


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class ContinuousStageParams:
    """单个课程学习阶段的参数"""

    start_step: int  # 阶段开始步数（全局步数）
    end_step: int  # 阶段结束步数（全局步数）
    event_type: ContinuousEventType  # 事件类型枚举
    trigger_prob: float = 0.004  # 每 step 触发概率（1000 步内约 1-2 次）
    # 新增：per-stage 权重范围（仅 WEIGHT_CHANGE 有效）
    weight_min: float | None = None  # None 表示使用全局默认值
    weight_max: float | None = None  # None 表示使用全局默认值
    # 新增：per-stage Outage walker 索引（仅 OUTAGE 有效）
    outage_walker_idx: int | None = None  # None 表示随机选择


@dataclass
class ContinuousCurriculumParams(BasePlaybookParams):
    """
    连续课程学习 Playbook 参数

    :param stages: 课程学习阶段列表
    :param min_trigger_step: 扰动最早触发步数（默认 200）
    :param disturbance_duration: 扰动持续时间（默认 300 步）
    :param weight_min: 权重最小值（默认 0.2）
    :param weight_max: 权重最大值（默认 2.0）
    :param outage_reduction: Outage 降额因子（固定 0.8 = 80%）
    """

    stages: list[ContinuousStageParams] = field(default_factory=list)
    min_trigger_step: int = 200  # 最早触发步数
    disturbance_duration: int = 300  # 扰动持续时间
    weight_min: float = 0.2
    weight_max: float = 2.0
    outage_reduction: float = 0.8  # 固定 80% 降频


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class ContinuousCurriculumPlaybook(MultiWalkerBasePlaybook):
    """
    连续课程学习 Playbook：训练用

    与 CurriculumPlaybook 类似，但使用连续权重尺度：
    - Weight: random.uniform(0.2, 2.0)
    - Outage: 固定 80% motor_reduction

    扰动控制逻辑：
    - step >= min_trigger_step 才开始考虑触发
    - 每次触发后维持 disturbance_duration 步
    - 维持期间不会触发新扰动
    - 维持结束后自动恢复正常状态
    """

    def __init__(
        self, name: str, params: ContinuousCurriculumParams | None = None
    ) -> None:
        super().__init__(name, params)
        self._initial_package_mass: float | None = None

        # ════════════════════════════════════════════════════════════════
        # 扰动状态跟踪（per-episode）
        # ════════════════════════════════════════════════════════════════
        self._disturbance_active: bool = False
        self._disturbance_start_step: int | None = None
        self._disturbance_type: ContinuousEventType | None = None
        self._affected_walker_idx: int | None = None  # Outage 影响的 walker

    def get_events(self) -> list["EventSpec"]:
        """课程学习 playbook 不包含预定义的 events"""
        return []

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时记录初始质量并重置扰动状态"""
        # ════════════════════════════════════════════════════════════════
        # 重置扰动状态
        # ════════════════════════════════════════════════════════════════
        self._disturbance_active = False
        self._disturbance_start_step = None
        self._disturbance_type = None
        self._affected_walker_idx = None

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
        Step 后处理扰动逻辑

        逻辑流程：
        1. 如果扰动激活中 → 检查是否需要恢复
        2. 如果扰动未激活 → 检查是否需要触发
        """
        episode_step = ctx.get("step", 0)
        global_step = ctx.get("estimated_global_step", 0)
        p = cast(ContinuousCurriculumParams, self.params)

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
            return

        # 概率检查
        if random.random() >= current_stage.trigger_prob:
            return

        # 触发扰动
        self._disturbance_active = True
        self._disturbance_start_step = episode_step
        self._disturbance_type = current_stage.event_type

        if current_stage.event_type == ContinuousEventType.WEIGHT_CHANGE:
            self._trigger_weight_change(env, ctx)
        elif current_stage.event_type == ContinuousEventType.OUTAGE:
            self._trigger_outage(env, ctx)

    def _restore_normal_state(
        self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]
    ) -> None:
        """恢复正常状态"""
        logger.info(
            "[ContinuousCurriculum] Episode步数 %d, 扰动持续结束, 恢复正常状态",
            ctx.get("step", 0),
        )

        if self._disturbance_type == ContinuousEventType.WEIGHT_CHANGE:
            self._restore_weight(env)
        elif self._disturbance_type == ContinuousEventType.OUTAGE:
            self._restore_outage(env)

        # 重置状态
        self._disturbance_active = False
        self._disturbance_start_step = None
        self._disturbance_type = None
        self._affected_walker_idx = None

    def _restore_weight(self, env: "MMARLMultiWalkerEnv") -> None:
        """恢复包裹重量到初始值"""
        root_env = env.root_env
        if root_env is None:
            return

        from .mw_continuous_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.package_weight = 1.0  # 恢复权重比例

        if self._initial_package_mass is not None and root_env.package is not None:
            root_env.package.mass = self._initial_package_mass

    def _restore_outage(self, env: "MMARLMultiWalkerEnv") -> None:
        """恢复 Walker 正常状态"""
        root_env = env.root_env
        if root_env is None or self._affected_walker_idx is None:
            return

        from .mw_continuous_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.outage_status[self._affected_walker_idx] = False
            root_env.outage_reduction[self._affected_walker_idx] = 0.0

    def _find_stage(
        self,
        global_step: int,
        stages: list[ContinuousStageParams],
    ) -> ContinuousStageParams | None:
        """查找当前阶段"""
        for stage in stages:
            if stage.start_step <= global_step < stage.end_step:
                return stage
        return None

    def _trigger_weight_change(
        self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]
    ) -> None:
        """触发连续权重变化扰动"""
        p = cast(ContinuousCurriculumParams, self.params)
        global_step = ctx.get("estimated_global_step", 0)
        
        # 查找当前阶段，优先使用 stage 配置，否则使用全局配置
        current_stage = self._find_stage(global_step, p.stages)
        w_min = (
            current_stage.weight_min
            if current_stage and current_stage.weight_min is not None
            else p.weight_min
        )
        w_max = (
            current_stage.weight_max
            if current_stage and current_stage.weight_max is not None
            else p.weight_max
        )

        # 均匀随机采样 [weight_min, weight_max]
        new_weight_ratio = random.uniform(w_min, w_max)

        logger.info(
            "[ContinuousCurriculum] 全局步数 %d, Episode步数 %d, "
            "触发 WeightChange: %.3f, 持续 %d 步",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            new_weight_ratio,
            p.disturbance_duration,
        )

        self._apply_weight_change(env.root_env, new_weight_ratio)

    def _trigger_outage(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """触发 Outage 扰动（固定 80% 降频）"""
        root_env = env.root_env
        if not hasattr(root_env, "n_walkers") or root_env.n_walkers == 0:
            logger.warning("n_walkers 为 0，跳过 outage 触发")
            return

        p = cast(ContinuousCurriculumParams, self.params)
        global_step = ctx.get("estimated_global_step", 0)

        # 查找当前阶段，优先使用 stage 配置，否则随机选择
        current_stage = self._find_stage(global_step, p.stages)
        walker_idx = (
            current_stage.outage_walker_idx
            if current_stage and current_stage.outage_walker_idx is not None
            else random.randint(0, root_env.n_walkers - 1)
        )
        self._affected_walker_idx = walker_idx

        logger.info(
            "[ContinuousCurriculum] 全局步数 %d, Episode步数 %d, "
            "触发 Outage: Walker%d (%.0f%%), 持续 %d 步",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            walker_idx,
            p.outage_reduction * 100,
            p.disturbance_duration,
        )

        self._apply_outage(root_env, walker_idx, p.outage_reduction)

    def _apply_weight_change(self, root_env: Any, new_weight_ratio: float) -> None:
        """修改包裹重量"""
        if root_env is None:
            logger.warning("root_env 为 None，跳过重量变化")
            return

        if not hasattr(root_env, "package") or root_env.package is None:
            logger.warning("package 未初始化，跳过重量变化")
            return

        DEFAULT_PACKAGE_MASS = 4.57
        if self._initial_package_mass is None:
            logger.warning(
                "未记录初始质量，使用默认值 %.2f",
                DEFAULT_PACKAGE_MASS,
            )
            self._initial_package_mass = DEFAULT_PACKAGE_MASS

        # 更新状态变量（用于 observation）
        from .mw_continuous_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.package_weight = new_weight_ratio

        # 更新物理质量
        root_env.package.mass = self._initial_package_mass * new_weight_ratio

    def _apply_outage(
        self, root_env: Any, walker_idx: int, motor_reduction: float
    ) -> None:
        """应用 Walker Outage"""
        if root_env is None:
            logger.warning("root_env 为 None，跳过 outage")
            return

        from .mw_continuous_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.outage_status[walker_idx] = True
            root_env.outage_reduction[walker_idx] = motor_reduction


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "ContinuousCurriculumPlaybook",
    "ContinuousCurriculumParams",
    "ContinuousStageParams",
    "ContinuousEventType",
]
