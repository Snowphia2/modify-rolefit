"""
持续车流注入事件

每个 control step 按 rate_per_step 持续注入车辆，与瞬时 TrafficSurgeEvent 平行。
独立使用时通过 params.start_step / end_step 指定窗口；
被 SumoCurriculumPlaybook 调度时，由 Playbook 内部自管累加器与 disturbance_duration。

设计取舍:
    - 状态（累加器、累计注入量）由 Event 实例自身持有，依赖 on_reset 在每个 episode
      开始时清零，与 TrafficSurgeEvent 的"无状态瞬时触发"形成对照。
    - 注入逻辑下沉到 traffic_surge_event.inject_vehicle_batch，避免重复造轮子。
"""

from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.sumo.mmarl.events.base_event import SumoBaseEvent
from mmarl.framework.envs.sumo.mmarl.events.params import ContinuousSurgeParams
from mmarl.framework.envs.sumo.mmarl.events.traffic_surge_event import (
    inject_vehicle_batch,
)
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.sumo.mmarl.mmarl_sumo_env import MMARLSumoEnv


class ContinuousTrafficSurgeEvent(SumoBaseEvent):
    """
    持续车流注入事件

    每个 control step 按 params.rate_per_step 注入车辆，
    支持亚速率（< 1）：用累加器（carry）每步累加，整数部分作为本步注入数。
    """

    def __init__(self, params: ContinuousSurgeParams | None = None) -> None:
        super().__init__(params)
        # ──────────────────────────────────────────────────────────
        # 累计统计：随 episode reset 清零
        # 工业标准的"亚速率"实现：跟踪 active_steps 与 attempted_total，
        # 每步注入数 = floor(active_steps * rate) - attempted_total，
        # 避免浮点累加误差（0.1+0.1+...+0.1 != 1.0 的经典坑）
        # ──────────────────────────────────────────────────────────
        self._active_steps: int = 0
        self._attempted_total: int = 0

    # ════════════════════════════════════════════════════════════════
    # 生命周期 hook
    # ════════════════════════════════════════════════════════════════
    def on_reset(self, env: "MMARLSumoEnv", ctx: dict[str, Any]) -> None:
        """每个 episode 开始时清零累计计数"""
        self._active_steps = 0
        self._attempted_total = 0

    def before_step(
        self,
        env: "MMARLSumoEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 前不做任何操作"""
        pass

    def after_step(
        self,
        env: "MMARLSumoEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 后按 rate_per_step 累加并注入

        :param env: SUMO 环境实例
        :param transition: transition 信息（未使用）
        :param ctx: 上下文信息，至少包含 step
        """
        if self.params is None:
            return

        p = cast(ContinuousSurgeParams, self.params)
        step = ctx.get("step", 0)

        # ──────────────────────────────────────────────────────────
        # 窗口检查：start_step / end_step 任一未命中则跳过
        # ──────────────────────────────────────────────────────────
        if p.start_step is not None and step < p.start_step:
            return
        if p.end_step is not None and step >= p.end_step:
            return

        # ──────────────────────────────────────────────────────────
        # 工业标准亚速率：本步应注入数 = floor(active_steps * rate) - attempted_total
        # 例：rate=0.3，第 4 个 active step 应累计注入 floor(4*0.3)=1 辆
        # ──────────────────────────────────────────────────────────
        self._active_steps += 1
        expected = int(self._active_steps * p.rate_per_step)
        n = expected - self._attempted_total
        if n <= 0:
            return
        self._attempted_total += n  # 用尝试数累加，inject 失败的不重试

        sumo = env.root_env.sumo  # type: ignore[assignment]
        added = inject_vehicle_batch(
            sumo=sumo,
            count=n,
            route_ids=p.route_ids,
            depart_lane=p.depart_lane,
            depart_speed=p.depart_speed,
            id_prefix=f"cont_{step}",
            env=env,
        )
        logger.debug(
            "[ContinuousTrafficSurgeEvent] Step %d: 注入 %d/%d 辆 "
            "(active_steps=%d, attempted_total=%d)",
            step,
            added,
            n,
            self._active_steps,
            self._attempted_total,
        )
