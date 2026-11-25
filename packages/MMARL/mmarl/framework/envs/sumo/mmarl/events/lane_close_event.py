"""
车道关闭事件

在指定步数时关闭指定车道，并重新路由受影响的车辆。
"""

from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.sumo.mmarl.events.base_event import SumoBaseEvent
from mmarl.framework.envs.sumo.mmarl.events.params import LaneCloseParams

if TYPE_CHECKING:
    from mmarl.framework.envs.sumo.mmarl.mmarl_sumo_env import MMARLSumoEnv


class LaneCloseEvent(SumoBaseEvent):
    """
    车道关闭事件

    在指定步数时关闭指定车道，并重新路由受影响的车辆。
    迁移自原始的 LaneCloseEventManager。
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
        step 后检查是否需要关闭车道

        :param env: SUMO 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(LaneCloseParams, self.params)
        current_step = ctx.get("step", 0)

        # 检查是否需要触发事件
        should_trigger = True
        if p.trigger_step is not None:
            should_trigger = current_step == p.trigger_step

        if not should_trigger:
            return

        # 获取 traci 对象（SUMO 的底层 API）
        sumo = env.root_env.sumo  # type: ignore[assignment]

        # 关闭车道
        lane_id = p.lane_id
        sumo.lane.setDisallowed(lane_id, ["all"])  # type: ignore[attr-defined]

        # 处理受影响的车辆
        # 从 lane_id 提取 edge 名称（例如 "A2B2_1" -> "A2B2"）
        edge_name = lane_id.rsplit("_", 1)[0] if "_" in lane_id else lane_id
        
        vehicle_ids = sumo.vehicle.getIDList()  # type: ignore[attr-defined]  # 获取所有车辆ID
        for vehId in vehicle_ids:
            route = sumo.vehicle.getRoute(vehId)  # type: ignore[attr-defined]  # 获取车辆当前路线（edge列表）
            if edge_name in route:
                waiting_time = sumo.vehicle.getWaitingTime(vehId)  # type: ignore[attr-defined]

                if waiting_time > p.waiting_time_threshold:
                    print(
                        f"Removed vehicle {vehId} because route contains edge {edge_name}"
                    )
                    sumo.vehicle.remove(vehId)  # type: ignore[attr-defined]
                else:
                    sumo.vehicle.rerouteEffort(vehId)  # type: ignore[attr-defined]

