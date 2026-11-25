"""
SUMO 课程学习 Playbook：训练用

基于 MapdnCurriculumPlaybook 的设计，适配 SUMO 环境：
- 支持 LaneCloseEvent（车道关闭）和 TrafficSurgeEvent（流量激增）两种扰动
- 基于全局步数（estimated_global_step）进行阶段切换
- 基于 episode 步数控制扰动触发时机和持续时间

扰动控制逻辑：
- min_trigger_step: 扰动最早触发步数（默认 30，episode 通常 100-200 步）
- disturbance_duration: 扰动持续时间（默认 60 步，确保在 episode 结束前恢复）
- trigger_prob: 每步触发概率（默认 0.004，1000 步内约 1-2 次）
"""

import random
from typing import Any, TYPE_CHECKING, cast
from dataclasses import dataclass, field
from enum import Enum

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.sumo.mmarl.playbooks.base_playbook import (
    SumoBasePlaybook,
)
from mmarl.framework.envs.sumo.mmarl.events import (
    LaneCloseEvent,
    LaneCloseParams,
    TrafficSurgeEvent,
    TrafficSurgeParams,
)
from mmarl.framework.envs.sumo.mmarl.events.traffic_surge_event import (
    inject_vehicle_batch,
)
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.sumo.mmarl.mmarl_sumo_env import MMARLSumoEnv


# ════════════════════════════════════════════════════════════════
# 枚举定义
# ════════════════════════════════════════════════════════════════


class SumoEventType(Enum):
    """SUMO 事件类型枚举"""

    LANE_CLOSE = "lane_close"
    TRAFFIC_SURGE = "traffic_surge"
    CONTINUOUS_SURGE = "continuous_surge"  # 持续车流注入扰动


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoStageParams:
    """单个课程学习阶段的参数"""

    start_step: int  # 阶段开始步数（全局步数）
    end_step: int  # 阶段结束步数（全局步数）
    event_type: SumoEventType  # 事件类型枚举
    trigger_prob: float = 0.004  # 每 step 触发概率（1000 步内约 1-2 次）
    # 新增：per-stage Surge 参数（覆盖全局默认值）
    surge_num_vehicles_min: int | None = None  # 流量激增最小车辆数
    surge_num_vehicles_max: int | None = None  # 流量激增最大车辆数
    # 新增：per-stage LaneClose 参数（覆盖全局默认值）
    lane_id: str | None = None  # 车道关闭的目标车道 ID
    # 新增：per-stage ContinuousSurge 参数（覆盖全局默认值）
    continuous_rate_min: float | None = None  # 持续注入最小速率（辆/控制步）
    continuous_rate_max: float | None = None  # 持续注入最大速率（辆/控制步）


@dataclass
class SumoCurriculumParams(BasePlaybookParams):
    """
    SUMO 课程学习 Playbook 参数

    :param stages: 课程学习阶段列表
    :param min_trigger_step: 扰动最早触发步数（默认 30，episode 通常 100-200 步）
    :param disturbance_duration: 扰动持续时间（默认 60 步，确保在 episode 结束前恢复）
    :param surge_num_vehicles_min: 流量激增最小车辆数（默认 20）
    :param surge_num_vehicles_max: 流量激增最大车辆数（默认 100）
    :param lane_id: 车道关闭的目标车道 ID（默认 "A2B2_1"）
    """

    stages: list[SumoStageParams] = field(default_factory=list)
    min_trigger_step: int = 30  # 最早触发步数
    disturbance_duration: int = 60  # 扰动持续时间
    surge_num_vehicles_min: int = 20  # 流量激增最小车辆数
    surge_num_vehicles_max: int = 100  # 流量激增最大车辆数
    lane_id: str = "A2B2_1"  # 车道关闭的目标车道 ID
    continuous_rate_min: float = 1.0  # 持续注入最小速率（辆/控制步）
    continuous_rate_max: float = 5.0  # 持续注入最大速率（辆/控制步）


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class SumoCurriculumPlaybook(SumoBasePlaybook):
    """
    SUMO 课程学习 Playbook：训练用

    特性：
    - 基于全局步数进行阶段切换（0-N 无扰动，N-M 引入车道关闭，M-P 引入流量激增）
    - 支持两种扰动类型：LaneCloseEvent 和 TrafficSurgeEvent
    - 随机采样流量激增车辆数（20-100 辆）

    扰动控制逻辑：
    - step >= min_trigger_step 才开始考虑触发
    - 每次触发后维持 disturbance_duration 步
    - 维持期间不会触发新扰动
    - 维持结束后自动恢复正常状态（车道关闭需要恢复，流量激增自然消散）
    """

    def __init__(self, name: str, params: SumoCurriculumParams | None = None) -> None:
        super().__init__(name, params)

        # ════════════════════════════════════════════════════════════════
        # 扰动状态跟踪（per-episode）
        # ════════════════════════════════════════════════════════════════
        self._disturbance_active: bool = False
        self._disturbance_start_step: int | None = None
        self._disturbance_type: SumoEventType | None = None
        self._current_lane_id: str | None = None  # 当前关闭的车道 ID
        self._current_surge_vehicles: int = 0  # 当前注入的车辆数
        # ──────────────────────────────────────────────────────────
        # 持续注入扰动专用状态
        # 亚速率走"应注入数 - 已尝试数"避免浮点累加误差
        # ──────────────────────────────────────────────────────────
        self._current_continuous_rate: float = 0.0  # 本次扰动采样到的速率
        self._continuous_active_steps: int = 0      # 持续注入已激活的步数
        self._continuous_attempted_total: int = 0   # 持续注入累计尝试数

    def get_events(self) -> list["EventSpec"]:
        """课程学习 playbook 不包含预定义的 events"""
        return []

    def on_reset(self, env: "MMARLSumoEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时重置扰动状态"""
        # ════════════════════════════════════════════════════════════════
        # 重置扰动状态
        # ════════════════════════════════════════════════════════════════
        self._disturbance_active = False
        self._disturbance_start_step = None
        self._disturbance_type = None
        self._current_lane_id = None
        self._current_surge_vehicles = 0
        self._current_continuous_rate = 0.0
        self._continuous_active_steps = 0
        self._continuous_attempted_total = 0

    def after_step(
        self,
        env: "MMARLSumoEnv",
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
        p = cast(SumoCurriculumParams, self.params)

        # ════════════════════════════════════════════════════════════════
        # 扰动激活中：检查是否需要恢复
        # ════════════════════════════════════════════════════════════════
        if self._disturbance_active:
            assert self._disturbance_start_step is not None
            elapsed = episode_step - self._disturbance_start_step

            # ────────────────────────────────────────────────────────
            # 持续注入扰动：每步用 floor(steps*rate) - attempted 算本步注入数
            # ────────────────────────────────────────────────────────
            if (
                self._disturbance_type == SumoEventType.CONTINUOUS_SURGE
                and elapsed < p.disturbance_duration
            ):
                self._continuous_active_steps += 1
                expected = int(
                    self._continuous_active_steps * self._current_continuous_rate
                )
                n = expected - self._continuous_attempted_total
                if n > 0:
                    self._continuous_attempted_total += n
                    inject_vehicle_batch(
                        sumo=env.root_env.sumo,  # type: ignore[attr-defined]
                        count=n,
                        route_ids=None,
                        depart_lane="best",
                        depart_speed="max",
                        id_prefix=f"cont_{episode_step}",
                        env=env,
                    )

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
            return  # 不在任何课程学习阶段（阶段 1：无扰动）

        # 概率检查
        if random.random() >= current_stage.trigger_prob:
            return

        # 触发扰动
        self._disturbance_active = True
        self._disturbance_start_step = episode_step
        self._disturbance_type = current_stage.event_type

        if current_stage.event_type == SumoEventType.LANE_CLOSE:
            self._trigger_lane_close(env, ctx, p, current_stage)
        elif current_stage.event_type == SumoEventType.TRAFFIC_SURGE:
            self._trigger_traffic_surge(env, ctx, p, current_stage)
        elif current_stage.event_type == SumoEventType.CONTINUOUS_SURGE:
            self._trigger_continuous_surge(env, ctx, p, current_stage)

    def _restore_normal_state(self, env: "MMARLSumoEnv", ctx: dict[str, Any]) -> None:
        """恢复正常状态"""
        logger.info(
            "[SumoCurriculum] Episode步数 %d, 扰动持续结束, 恢复正常状态",
            ctx.get("step", 0),
        )

        if self._disturbance_type == SumoEventType.LANE_CLOSE:
            self._restore_lane(env, ctx)
        elif self._disturbance_type == SumoEventType.TRAFFIC_SURGE:
            # 流量激增不需要显式恢复，车辆会自然完成行程
            logger.debug("[SumoCurriculum] 流量激增车辆将自然完成行程，无需显式恢复")
        elif self._disturbance_type == SumoEventType.CONTINUOUS_SURGE:
            # 持续注入：停止灌车即"恢复"，残余车辆自然完成行程
            logger.debug(
                "[SumoCurriculum] 持续注入停止，残余车辆将自然完成行程，无需显式恢复"
            )

        # 重置状态
        self._disturbance_active = False
        self._disturbance_start_step = None
        self._disturbance_type = None
        self._current_lane_id = None
        self._current_surge_vehicles = 0
        self._current_continuous_rate = 0.0
        self._continuous_active_steps = 0
        self._continuous_attempted_total = 0

    def _restore_lane(self, env: "MMARLSumoEnv", ctx: dict[str, Any]) -> None:
        """恢复车道：重新开放关闭的车道"""
        if self._current_lane_id is None:
            return

        sumo = env.root_env.sumo  # type: ignore[assignment]
        current_step = ctx.get("step", 0)

        # 重新开放车道
        sumo.lane.setDisallowed(self._current_lane_id, [])  # type: ignore[attr-defined]

        # 重新路由受影响的车辆
        vehicle_ids = sumo.vehicle.getIDList()  # type: ignore[attr-defined]
        edge_name = (
            self._current_lane_id.rsplit("_", 1)[0]
            if "_" in self._current_lane_id
            else self._current_lane_id
        )

        for vehId in vehicle_ids:
            route = sumo.vehicle.getRoute(vehId)  # type: ignore[attr-defined]
            if edge_name in route:
                sumo.vehicle.rerouteEffort(vehId)  # type: ignore[attr-defined]

        logger.info(
            "[SumoCurriculum] Step %d: 恢复车道 %s",
            current_step,
            self._current_lane_id,
        )

    def _find_stage(
        self,
        global_step: int,
        stages: list[SumoStageParams],
    ) -> SumoStageParams | None:
        """查找当前阶段"""
        for stage in stages:
            if stage.start_step <= global_step < stage.end_step:
                return stage
        return None

    def _trigger_lane_close(
        self,
        env: "MMARLSumoEnv",
        ctx: dict[str, Any],
        params: SumoCurriculumParams,
        stage: SumoStageParams,
    ) -> None:
        """触发车道关闭扰动"""
        # 优先使用 per-stage 参数，否则使用全局默认值
        lane_id = stage.lane_id if stage.lane_id is not None else params.lane_id
        self._current_lane_id = lane_id

        logger.info(
            "[SumoCurriculum] 全局步数 %d, Episode步数 %d, "
            "触发 LaneClose: %s, 持续 %d 步",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            lane_id,
            params.disturbance_duration,
        )

        self._apply_lane_close(env, ctx, lane_id)

    def _trigger_traffic_surge(
        self,
        env: "MMARLSumoEnv",
        ctx: dict[str, Any],
        params: SumoCurriculumParams,
        stage: SumoStageParams,
    ) -> None:
        """触发流量激增扰动"""
        # 优先使用 per-stage 参数，否则使用全局默认值
        surge_min = (
            stage.surge_num_vehicles_min
            if stage.surge_num_vehicles_min is not None
            else params.surge_num_vehicles_min
        )
        surge_max = (
            stage.surge_num_vehicles_max
            if stage.surge_num_vehicles_max is not None
            else params.surge_num_vehicles_max
        )

        # 均匀随机采样 [surge_min, surge_max]
        num_vehicles = random.randint(surge_min, surge_max)
        self._current_surge_vehicles = num_vehicles

        logger.info(
            "[SumoCurriculum] 全局步数 %d, Episode步数 %d, "
            "触发 TrafficSurge: %d 辆 (范围: %d-%d), 持续 %d 步",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            num_vehicles,
            surge_min,
            surge_max,
            params.disturbance_duration,
        )

        self._apply_traffic_surge(env, ctx, num_vehicles)

    def _trigger_continuous_surge(
        self,
        env: "MMARLSumoEnv",
        ctx: dict[str, Any],
        params: SumoCurriculumParams,
        stage: SumoStageParams,
    ) -> None:
        """
        触发持续注入扰动

        采样本次扰动的速率，并在第一帧就开始注入。
        后续每个 step 由 after_step 的"激活中"分支接力注入，
        直到 disturbance_duration 步后停止。
        """
        # ────────────────────────────────────────────────────────────
        # 优先使用 per-stage 参数，否则回落到全局默认值
        # ────────────────────────────────────────────────────────────
        rate_min = (
            stage.continuous_rate_min
            if stage.continuous_rate_min is not None
            else params.continuous_rate_min
        )
        rate_max = (
            stage.continuous_rate_max
            if stage.continuous_rate_max is not None
            else params.continuous_rate_max
        )

        # 均匀采样 [rate_min, rate_max]，允许 float
        self._current_continuous_rate = random.uniform(rate_min, rate_max)
        # 第一帧算作 active_steps=1，保证 rate>=1 时第一帧就有注入
        self._continuous_active_steps = 1
        self._continuous_attempted_total = 0

        logger.info(
            "[SumoCurriculum] 全局步数 %d, Episode步数 %d, "
            "触发 ContinuousSurge: rate=%.2f 辆/步 (范围: %.2f-%.2f), 持续 %d 步",
            ctx.get("estimated_global_step", 0),
            ctx.get("step", 0),
            self._current_continuous_rate,
            rate_min,
            rate_max,
            params.disturbance_duration,
        )

        # ────────────────────────────────────────────────────────────
        # 第一帧立即注入：与 surge/lane_close 在 trigger 帧就生效保持一致
        # ────────────────────────────────────────────────────────────
        expected = int(self._continuous_active_steps * self._current_continuous_rate)
        n = expected - self._continuous_attempted_total
        if n > 0:
            self._continuous_attempted_total += n
            inject_vehicle_batch(
                sumo=env.root_env.sumo,  # type: ignore[attr-defined]
                count=n,
                route_ids=None,
                depart_lane="best",
                depart_speed="max",
                id_prefix=f"cont_{ctx.get('step', 0)}",
                env=env,
            )

    def _apply_lane_close(
        self, env: "MMARLSumoEnv", ctx: dict[str, Any], lane_id: str
    ) -> None:
        """应用车道关闭：创建并触发 LaneCloseEvent"""
        current_step = ctx.get("step", 0)

        # 创建 LaneCloseEvent
        event = LaneCloseEvent(
            params=LaneCloseParams(
                trigger_step=current_step,
                lane_id=lane_id,
            ),
        )

        # 触发事件（直接调用 after_step，因为 LaneCloseEvent 在 after_step 中实现）
        event.after_step(env, {}, ctx)

        logger.info(
            "[SumoCurriculum] Step %d: 应用 LaneClose %s",
            current_step,
            lane_id,
        )

    def _apply_traffic_surge(
        self, env: "MMARLSumoEnv", ctx: dict[str, Any], num_vehicles: int
    ) -> None:
        """应用流量激增：创建并触发 TrafficSurgeEvent"""
        current_step = ctx.get("step", 0)

        # 创建 TrafficSurgeEvent
        event = TrafficSurgeEvent(
            params=TrafficSurgeParams(
                trigger_step=current_step,
                num_vehicles=num_vehicles,
                route_ids=None,  # None 表示随机选择所有可用路由
            ),
        )

        # 触发事件（直接调用 after_step，因为 TrafficSurgeEvent 在 after_step 中实现）
        event.after_step(env, {}, ctx)

        logger.info(
            "[SumoCurriculum] Step %d: 应用 TrafficSurge %d 辆",
            current_step,
            num_vehicles,
        )


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "SumoCurriculumPlaybook",
    "SumoCurriculumParams",
    "SumoStageParams",
    "SumoEventType",
]
