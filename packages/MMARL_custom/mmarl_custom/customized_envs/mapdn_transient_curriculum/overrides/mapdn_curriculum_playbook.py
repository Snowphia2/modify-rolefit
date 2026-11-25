"""
MAPDN 课程学习 Playbook：训练用（支持 Outage）

基于 MapdnCurriculumPlaybook，添加 Agent Outage 支持：
- 使用 LoadAddEvent 进行负载扰动（支持负值）
- 使用 AgentOutageEvent 进行 agent outage 扰动
- 基于全局步数（estimated_global_step）进行阶段切换
- 基于 episode 步数控制扰动触发时机和持续时间

扰动控制逻辑：
- min_trigger_step: 扰动最早触发步数（默认 50，episode 共 240 步）
- disturbance_duration: 扰动持续时间（默认 100 步，确保在 episode 结束前恢复）
- trigger_prob: 每步触发概率（默认 0.004，1000 步内约 1-2 次）
"""

import random
from typing import Any, TYPE_CHECKING, cast
from dataclasses import dataclass, field
from enum import Enum

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.mapdn.mmarl.playbooks.base_playbook import (
    MapdnBasePlaybook,
)
from mmarl.framework.envs.mapdn.mmarl.events import LoadAddEvent, LoadAddParams
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.mapdn.mmarl.mmarl_mapdn_env import MMARLMapdnEnv


# ════════════════════════════════════════════════════════════════
# 枚举定义
# ════════════════════════════════════════════════════════════════


class MapdnEventType(Enum):
    """MAPDN 事件类型枚举"""

    LOAD_ADD = "load_add"
    OUTAGE = "outage"


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnStageParams:
    """单个课程学习阶段的参数"""

    start_step: int  # 阶段开始步数（全局步数）
    end_step: int  # 阶段结束步数（全局步数）
    event_type: MapdnEventType  # 事件类型枚举
    trigger_prob: float = 0.004  # 每 step 触发概率（1000 步内约 1-2 次）
    # per-stage 负载增加值范围（仅 LOAD_ADD 有效）
    add_value_min: float | None = None  # None 表示使用全局默认值
    add_value_max: float | None = None  # None 表示使用全局默认值
    # per-stage Outage agent 索引（仅 OUTAGE 有效）
    outage_agent_idx: int | None = None  # None 表示随机选择
    # per-stage Outage 降额因子（仅 OUTAGE 有效）
    outage_reduction: float | None = None  # None 表示使用全局默认值


@dataclass
class MapdnCurriculumParams(BasePlaybookParams):
    """
    MAPDN 课程学习 Playbook 参数

    :param stages: 课程学习阶段列表
    :param min_trigger_step: 扰动最早触发步数（默认 50，episode 共 240 步）
    :param disturbance_duration: 扰动持续时间（默认 100 步，确保在 episode 结束前恢复）
    :param add_value_min: 负载增加值最小值（默认 -1.0 Mvar，支持负值）
    :param add_value_max: 负载增加值最大值（默认 1.0 Mvar）
    :param ramp_up_steps: 负载线性爬升步数
    :param hold_steps: 负载维持步数
    :param ramp_down_steps: 负载线性降低步数
    :param outage_reduction: Outage 降额因子（默认 0.8 = 80%）
    """

    stages: list[MapdnStageParams] = field(default_factory=list)
    min_trigger_step: int = 50  # 最早触发步数（episode 共 240 步）
    disturbance_duration: int = 100  # 扰动持续时间（确保在 episode 结束前恢复）
    add_value_min: float = -1.0  # 支持负值（减小负载）
    add_value_max: float = 1.0
    ramp_up_steps: int = 20
    hold_steps: int = 60
    ramp_down_steps: int = 20
    outage_reduction: float = 0.8  # 固定 80% 降额


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class MapdnCurriculumPlaybook(MapdnBasePlaybook):
    """
    MAPDN 课程学习 Playbook：训练用（支持 Outage）

    特性：
    - 基于全局步数进行阶段切换
    - 使用 LoadAddEvent 进行负载扰动（支持负值）
    - 使用 AgentOutageEvent 进行 agent outage 扰动
    - 随机采样负载增加值（-1.0~1.0 Mvar）

    扰动控制逻辑：
    - step >= min_trigger_step 才开始考虑触发
    - 每次触发后维持 disturbance_duration 步
    - 维持期间不会触发新扰动
    - 维持结束后自动恢复正常状态
    """

    def __init__(
        self, name: str, params: MapdnCurriculumParams | None = None
    ) -> None:
        super().__init__(name, params)

        # ════════════════════════════════════════════════════════════════
        # 扰动状态跟踪（per-episode）
        # ════════════════════════════════════════════════════════════════
        self._disturbance_active: bool = False
        self._disturbance_start_step: int | None = None
        self._disturbance_type: MapdnEventType | None = None
        self._current_add_value: float = 0.0  # 当前负载增加值
        self._target_add_value: float = 0.0  # 目标峰值（用于线性爬升）
        self._affected_agent_idx: int | None = None  # Outage 影响的 agent

    def get_events(self) -> list["EventSpec"]:
        """课程学习 playbook 不包含预定义的 events"""
        return []

    def before_step(
        self,
        env: "MMARLMapdnEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        Step 前处理 outage 动作缩放

        如果 agent 处于 outage 状态，缩放其动作。
        """
        from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides.interface import (
            MapdnTransientCurriculumInterface,
        )

        if isinstance(env, MapdnTransientCurriculumInterface):
            p = cast(MapdnCurriculumParams, self.params)
            for agent_idx in range(6):  # MAPDN 有 6 个 agent
                if env.get_outage_status(agent_idx):
                    if 0 <= agent_idx < len(actions):
                        # 缩放动作（使用全局 outage_reduction）
                        actions[agent_idx] = actions[agent_idx] * (1 - p.outage_reduction)

    def on_reset(self, env: "MMARLMapdnEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时重置扰动状态"""
        # ════════════════════════════════════════════════════════════════
        # 重置扰动状态
        # ════════════════════════════════════════════════════════════════
        self._disturbance_active = False
        self._disturbance_start_step = None
        self._disturbance_type = None
        self._current_add_value = 0.0
        self._target_add_value = 0.0
        self._affected_agent_idx = None

        # 清除所有 outage 状态
        from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides.interface import (
            MapdnTransientCurriculumInterface,
        )

        if isinstance(env, MapdnTransientCurriculumInterface):
            env.clear_all_outage()

    def after_step(
        self,
        env: "MMARLMapdnEnv",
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
        p = cast(MapdnCurriculumParams, self.params)

        # ════════════════════════════════════════════════════════════════
        # 扰动激活中：检查是否需要恢复
        # ════════════════════════════════════════════════════════════════
        if self._disturbance_active:
            assert self._disturbance_start_step is not None
            elapsed = episode_step - self._disturbance_start_step

            if self._disturbance_type == MapdnEventType.LOAD_ADD:
                self._update_load_add(env, ctx, p, elapsed)
                if self._is_ramp_finished(p, elapsed):
                    self._finish_load_add(env, ctx)
                return  # 激活期间不触发新扰动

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
            return  # 不在任何课程学习阶段

        # 概率检查
        if random.random() >= current_stage.trigger_prob:
            return

        # 触发扰动
        self._disturbance_active = True
        self._disturbance_start_step = episode_step
        self._disturbance_type = current_stage.event_type

        if current_stage.event_type == MapdnEventType.LOAD_ADD:
            self._trigger_load_add(env, ctx, p, current_stage)
        elif current_stage.event_type == MapdnEventType.OUTAGE:
            self._trigger_outage(env, ctx, p, current_stage)

    def _restore_normal_state(
        self, env: "MMARLMapdnEnv", ctx: dict[str, Any]
    ) -> None:
        """恢复正常状态"""
        logger.info(
            "[MapdnCurriculum] Episode步数 %d, 扰动持续结束, 恢复正常状态",
            ctx.get("step", 0),
        )

        if self._disturbance_type == MapdnEventType.LOAD_ADD:
            self._restore_load(env, ctx)
        elif self._disturbance_type == MapdnEventType.OUTAGE:
            self._restore_outage(env, ctx)

        # 重置状态
        self._disturbance_active = False
        self._disturbance_start_step = None
        self._disturbance_type = None
        self._current_add_value = 0.0
        self._target_add_value = 0.0
        self._affected_agent_idx = None

    def _restore_load(self, env: "MMARLMapdnEnv", ctx: dict[str, Any]) -> None:
        """恢复负载：创建反向 LoadAddEvent（负值）"""
        current_step = ctx.get("step", 0)

        # 创建反向 LoadAddEvent（负值恢复）
        event = LoadAddEvent(
            params=LoadAddParams(
                trigger_step=current_step,
                add_value=-self._current_add_value,
            ),
        )

        # 触发事件
        event.after_step(env, {}, ctx)

        logger.info(
            "[MapdnCurriculum] Step %d: 恢复正常负载（移除 %.3f Mvar）",
            current_step,
            self._current_add_value,
        )

    def _restore_outage(self, env: "MMARLMapdnEnv", ctx: dict[str, Any]) -> None:
        """恢复 Agent 正常状态"""
        if self._affected_agent_idx is None:
            return

        from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides.interface import (
            MapdnTransientCurriculumInterface,
        )

        if isinstance(env, MapdnTransientCurriculumInterface):
            env.set_outage_status(self._affected_agent_idx, False)
            logger.info(
                "[MapdnCurriculum] Step %d: 恢复 Agent %d 正常状态",
                ctx.get("step", 0),
                self._affected_agent_idx,
            )

    def _find_stage(
        self,
        global_step: int,
        stages: list[MapdnStageParams],
    ) -> MapdnStageParams | None:
        """查找当前阶段"""
        for stage in stages:
            if stage.start_step <= global_step < stage.end_step:
                return stage
        return None

    def _trigger_load_add(
        self,
        env: "MMARLMapdnEnv",
        ctx: dict[str, Any],
        params: MapdnCurriculumParams,
        current_stage: MapdnStageParams,
    ) -> None:
        """触发负载增加扰动"""
        # 优先使用 stage 配置，否则使用全局配置
        add_value_min = (
            current_stage.add_value_min
            if current_stage.add_value_min is not None
            else params.add_value_min
        )
        add_value_max = (
            current_stage.add_value_max
            if current_stage.add_value_max is not None
            else params.add_value_max
        )

        # 均匀随机采样 [add_value_min, add_value_max]
        add_value = random.uniform(add_value_min, add_value_max)
        self._target_add_value = add_value
        self._current_add_value = 0.0

        logger.info(
            "[MapdnCurriculum] 全局步数 %d, Episode步数 %d, "
            "触发 LoadAdd: %.3f Mvar (范围: %.3f~%.3f), "
            "爬升 %d / 维持 %d / 降低 %d",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            add_value,
            add_value_min,
            add_value_max,
            params.ramp_up_steps,
            params.hold_steps,
            params.ramp_down_steps,
        )

        self._update_load_add(env, ctx, params, elapsed=0)

    def _trigger_outage(
        self,
        env: "MMARLMapdnEnv",
        ctx: dict[str, Any],
        params: MapdnCurriculumParams,
        current_stage: MapdnStageParams,
    ) -> None:
        """触发 Agent Outage 扰动"""
        # 优先使用 stage 配置，否则随机选择
        agent_idx = (
            current_stage.outage_agent_idx
            if current_stage.outage_agent_idx is not None
            else random.randint(0, 5)  # MAPDN 有 6 个 agent (0-5)
        )
        self._affected_agent_idx = agent_idx

        # 优先使用 stage 配置，否则使用全局配置
        reduction = (
            current_stage.outage_reduction
            if current_stage.outage_reduction is not None
            else params.outage_reduction
        )

        logger.info(
            "[MapdnCurriculum] 全局步数 %d, Episode步数 %d, "
            "触发 Outage: Agent %d (%.0f%%), 持续 %d 步",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            agent_idx,
            reduction * 100,
            params.disturbance_duration,
        )

        self._apply_outage(env, agent_idx, reduction)

    def _apply_load_add(
        self, env: "MMARLMapdnEnv", ctx: dict[str, Any], add_value: float
    ) -> None:
        """应用负载增量：创建并触发 LoadAddEvent"""
        current_step = ctx.get("step", 0)

        # 创建 LoadAddEvent
        event = LoadAddEvent(
            params=LoadAddParams(
                trigger_step=current_step,
                add_value=add_value,
            ),
        )

        # 触发事件（直接调用 after_step，因为 LoadAddEvent 在 after_step 中实现）
        event.after_step(env, {}, ctx)

    # ════════════════════════════════════════════════════════════════
    # 线性爬升逻辑（LOAD_ADD）
    # ════════════════════════════════════════════════════════════════

    def _get_ramp_profile(self, params: MapdnCurriculumParams) -> tuple[int, int, int]:
        """获取线性爬升配置（避免 0 步导致除零）"""
        ramp_up = max(1, params.ramp_up_steps)
        hold = max(0, params.hold_steps)
        ramp_down = max(1, params.ramp_down_steps)
        return ramp_up, hold, ramp_down

    def _calc_target_add_value(
        self, target_value: float, elapsed: int, ramp_up: int, hold: int, ramp_down: int
    ) -> float:
        """根据 elapsed 计算当前目标负载值"""
        step_index = elapsed + 1
        if step_index <= ramp_up:
            return target_value * step_index / ramp_up
        if step_index <= ramp_up + hold:
            return target_value
        down_index = step_index - (ramp_up + hold)
        return target_value * (1 - down_index / ramp_down)

    def _update_load_add(
        self,
        env: "MMARLMapdnEnv",
        ctx: dict[str, Any],
        params: MapdnCurriculumParams,
        elapsed: int,
    ) -> None:
        """按线性曲线更新负载（只应用增量差值）"""
        ramp_up, hold, ramp_down = self._get_ramp_profile(params)
        target_value = self._calc_target_add_value(
            self._target_add_value, elapsed, ramp_up, hold, ramp_down
        )
        delta = target_value - self._current_add_value
        if abs(delta) < 1e-12:
            return
        self._apply_load_add(env, ctx, delta)
        self._current_add_value = target_value

    def _is_ramp_finished(self, params: MapdnCurriculumParams, elapsed: int) -> bool:
        """判断线性过程是否结束（到达归零步）"""
        ramp_up, hold, ramp_down = self._get_ramp_profile(params)
        total_steps = ramp_up + hold + ramp_down
        return elapsed >= total_steps - 1

    def _finish_load_add(self, env: "MMARLMapdnEnv", ctx: dict[str, Any]) -> None:
        """结束负载扰动并重置状态（确保归零）"""
        if abs(self._current_add_value) > 1e-12:
            self._apply_load_add(env, ctx, -self._current_add_value)
            logger.info(
                "[MapdnCurriculum] Step %d: 负载扰动结束，归零 %.6f",
                ctx.get("step", 0),
                self._current_add_value,
            )
        self._disturbance_active = False
        self._disturbance_start_step = None
        self._disturbance_type = None
        self._current_add_value = 0.0
        self._target_add_value = 0.0

    def _apply_outage(
        self, env: "MMARLMapdnEnv", agent_idx: int, reduction: float
    ) -> None:
        """应用 Agent Outage"""
        from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides.interface import (
            MapdnTransientCurriculumInterface,
        )

        if isinstance(env, MapdnTransientCurriculumInterface):
            env.set_outage_status(agent_idx, True)
            logger.info(
                "[MapdnCurriculum] 设置 Agent %d outage 状态为 True",
                agent_idx,
            )


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "MapdnCurriculumPlaybook",
    "MapdnCurriculumParams",
    "MapdnStageParams",
    "MapdnEventType",
]
