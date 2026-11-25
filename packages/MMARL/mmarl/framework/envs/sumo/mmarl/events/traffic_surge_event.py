"""
流量激增事件

在指定步数时通过 TraCI 动态添加车辆，模拟交通流量激增。

模块级 helper:
    - resolve_route_id   : 把 flow 路由转换为可复用真实 route（处理 libsumo 的 flow id 不稳定）
    - inject_vehicle_batch: 通用批量注入车辆，供 TrafficSurgeEvent /
      ContinuousTrafficSurgeEvent / SumoCurriculumPlaybook 共用
"""

import random
from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.sumo.mmarl.events.base_event import SumoBaseEvent
from mmarl.framework.envs.sumo.mmarl.events.params import TrafficSurgeParams
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.sumo.mmarl.mmarl_sumo_env import MMARLSumoEnv


# ════════════════════════════════════════════════════════════════
# 模块级 helper：路由 ID 解析
# ════════════════════════════════════════════════════════════════
def resolve_route_id(env: Any, sumo: Any, raw_route_id: str) -> str:
    """
    将 flow 路由（!flow_*）映射为可复用的真实 route。

    libsumo 对 flow id 不稳定，直接传入会失败；这里把 edges 抽出来注册一条
    safe 的固定 route，并在 env.root_env._surge_route_map 上做缓存。

    :param env: MMARL SUMO env，用于挂载 cache（None 时跳过缓存）
    :param sumo: traci/libsumo 句柄
    :param raw_route_id: 原始路由 ID
    :return: 可被 sumo.vehicle.add 接受的 route ID
    """
    if not raw_route_id.startswith("!flow_"):
        return raw_route_id

    cache = None
    if env is not None:
        cache = getattr(env.root_env, "_surge_route_map", None)
        if cache is None:
            cache = {}
            try:
                setattr(env.root_env, "_surge_route_map", cache)
            except Exception:
                cache = None

    if cache is not None and raw_route_id in cache:
        return cache[raw_route_id]

    try:
        edges = sumo.route.getEdges(raw_route_id)
    except Exception:
        return raw_route_id

    safe_id = "surge_route_" + raw_route_id.lstrip("!").replace(".", "_")
    try:
        if safe_id not in sumo.route.getIDList():
            sumo.route.add(safe_id, edges)
    except Exception:
        return raw_route_id

    if cache is not None:
        cache[raw_route_id] = safe_id
    return safe_id


# ════════════════════════════════════════════════════════════════
# 模块级 helper：批量注入车辆
# ════════════════════════════════════════════════════════════════
def inject_vehicle_batch(
    sumo: Any,
    count: int,
    route_ids: list[str] | None,
    depart_lane: str,
    depart_speed: str,
    id_prefix: str,
    env: Any = None,
) -> int:
    """
    按 count 数量批量注入车辆。

    供以下三处共用:
        1. TrafficSurgeEvent.after_step（瞬时注入）
        2. ContinuousTrafficSurgeEvent.after_step（持续注入）
        3. SumoCurriculumPlaybook 持续注入分支

    :param sumo: traci/libsumo 句柄
    :param count: 本次注入的车辆数（<=0 时直接返回 0）
    :param route_ids: 候选路由列表；None 表示从 sumo 当前所有路由随机选
    :param depart_lane: 出发车道（"best", "first", "random" 等）
    :param depart_speed: 出发速度（"max" 或数值字符串）
    :param id_prefix: 车辆 ID 前缀，用于避免 ID 冲突
    :param env: MMARL SUMO env，用于路由缓存（可选）
    :return: 实际成功注入的数量
    """
    if count <= 0:
        return 0

    if route_ids is not None:
        available = list(route_ids)
    else:
        available = list(sumo.route.getIDList())

    if not available:
        logger.warning(
            "[inject_vehicle_batch] 没有可用路由，跳过注入 (prefix=%s, count=%d)",
            id_prefix,
            count,
        )
        return 0

    added = 0
    for i in range(count):
        veh_id = f"{id_prefix}_{i}"
        rid = random.choice(available)
        resolved = resolve_route_id(env, sumo, rid)
        try:
            sumo.vehicle.add(
                veh_id,
                resolved,
                departLane=depart_lane,
                departSpeed=depart_speed,
            )
            added += 1
        except Exception as e:
            logger.debug(
                "[inject_vehicle_batch] 添加车辆 %s 失败: %s", veh_id, str(e)
            )
    return added


# ════════════════════════════════════════════════════════════════
# Event 实现
# ════════════════════════════════════════════════════════════════
class TrafficSurgeEvent(SumoBaseEvent):
    """
    流量激增事件

    在指定步数时通过 TraCI 动态添加车辆，模拟交通流量激增。
    使用 traci.vehicle.add() 在运行时注入额外车辆，实现动态流量控制。
    """

    def on_reset(self, env: "MMARLSumoEnv", ctx: dict[str, Any]) -> None:
        """重置时不做任何操作"""
        pass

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
        step 后检查是否需要触发流量激增

        :param env: SUMO 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(TrafficSurgeParams, self.params)
        current_step = ctx.get("step", 0)

        # ──────────────────────────────────────────────────────────
        # 触发条件：trigger_step 命中或未指定（None=立即触发）
        # ──────────────────────────────────────────────────────────
        should_trigger = True
        if p.trigger_step is not None:
            should_trigger = current_step == p.trigger_step
        if not should_trigger:
            return

        sumo = env.root_env.sumo  # type: ignore[assignment]
        added = inject_vehicle_batch(
            sumo=sumo,
            count=p.num_vehicles,
            route_ids=p.route_ids,
            depart_lane=p.depart_lane,
            depart_speed=p.depart_speed,
            id_prefix=f"surge_{current_step}",
            env=env,
        )
        logger.info(
            "[TrafficSurgeEvent] Step %d: 成功注入 %d/%d 辆车辆",
            current_step,
            added,
            p.num_vehicles,
        )
