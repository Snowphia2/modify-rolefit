"""三个互不依赖的SUMO事件；不读取actor、预测器或交通评价结果。"""

from abc import abstractmethod
from dataclasses import asdict
import json
import math
from typing import Any, Generic, TypeVar

from common_logger import get_logger
from mmarl.framework.core.env.plugins.core.events import BaseEvent

from .params import DirectionalSurgeParams, RoadSlowdownParams, TemporaryLaneClosureParams, WindowParams

P = TypeVar('P', bound=WindowParams)
logger = get_logger(__name__)


class WindowEvent(BaseEvent, Generic[P]):
    def __init__(self, params: P):
        super().__init__(params)
        self.config = params
        self.started = False
        self.finished = False
        self.records: list[dict[str, Any]] = []

    def on_reset(self, env: Any, ctx: dict[str, Any]) -> None:
        # 框架在底层reset前调用；此处只清状态，不访问旧TraCI连接。
        self.started = self.finished = False
        self.records.clear()

    def record(self, env: Any, phase: str, **details: Any) -> None:
        row = dict(name=self.config.name, phase=phase, time_s=env.root_env.sim_step,
                   elapsed_s=env.root_env.sim_step-env.config.begin_time,
                   config=asdict(self.config), **details)
        self.records.append(row)
        logger.info('[SUMO disturbance] %s', json.dumps(row))

    def before_step(self, env: Any, actions: list[Any], ctx: dict[str, Any]) -> None:
        now = env.root_env.sim_step - env.config.begin_time
        if not self.started and self.config.start_s <= now < self.config.end_s:
            self.activate(env)
            self.started = True
            self.record(env, 'start')
        if self.started and not self.finished and now >= self.config.end_s:
            self.restore(env)
            self.finished = True
            self.record(env, 'end')

    def after_step(self, env: Any, transition: dict[str, Any], ctx: dict[str, Any]) -> None:
        # end_s等于最后一步终点时也必须恢复。
        if self.started and not self.finished and env.root_env.sim_step-env.config.begin_time >= self.config.end_s:
            self.restore(env)
            self.finished = True
            self.record(env, 'end')

    @abstractmethod
    def activate(self, env: Any) -> None: ...

    @abstractmethod
    def restore(self, env: Any) -> None: ...


class DirectionalSurgeEvent(WindowEvent[DirectionalSurgeParams]):
    def activate(self, env: Any) -> None:
        p = self.config
        sumo = env.root_env.sumo
        route = f'mmarl_disturbance_{p.name}'
        sumo.route.add(route, p.route_edges)
        # 等间隔确定性需求；不同策略积压不同，不改变计划车辆数/路线/出发时刻。
        # k/rate从0开始；窗口右端点不注入。此处提交计划，不代表已成功入网。
        duration = p.end_s-p.start_s
        count = math.ceil(duration*p.extra_vehicles_per_s-1e-9)
        for i in range(count):
            depart = env.config.begin_time+p.start_s+i/p.extra_vehicles_per_s
            sumo.vehicle.add(f'{route}_{i}', route, depart=f'{depart:.9f}',
                             departLane='best', departSpeed='max')
        self.record(env, 'demand_scheduled', planned_vehicles=count, route_id=route)

    def restore(self, env: Any) -> None:
        # 到期停止新增需求，已计划/积压/在网车辆继续保留。
        pass


class RoadSlowdownEvent(WindowEvent[RoadSlowdownParams]):
    def activate(self, env: Any) -> None:
        sumo = env.root_env.sumo
        edge = self.config.edge_id
        self.original_speeds = {
            f'{edge}_{i}': sumo.lane.getMaxSpeed(f'{edge}_{i}')
            for i in range(sumo.edge.getLaneNumber(edge))
        }
        for lane, speed in self.original_speeds.items():
            sumo.lane.setMaxSpeed(lane, speed*self.config.speed_factor)
        self.record(env, 'speed_changed', original_speeds=self.original_speeds)

    def restore(self, env: Any) -> None:
        for lane, speed in self.original_speeds.items():
            env.root_env.sumo.lane.setMaxSpeed(lane, speed)


class TemporaryLaneClosureEvent(WindowEvent[TemporaryLaneClosureParams]):
    def activate(self, env: Any) -> None:
        lane = self.config.lane_id
        self.original_allowed = list(env.root_env.sumo.lane.getAllowed(lane))
        env.root_env.sumo.lane.setDisallowed(lane, ['all'])
        self.record(env, 'lane_closed', original_allowed=self.original_allowed)

    def restore(self, env: Any) -> None:
        # getAllowed返回完整有效权限；空列表表示允许全部。
        env.root_env.sumo.lane.setAllowed(self.config.lane_id, self.original_allowed)
