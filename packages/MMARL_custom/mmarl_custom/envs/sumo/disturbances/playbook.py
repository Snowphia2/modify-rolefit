"""声明式组合独立事件，统一检查路网、时间网格和资源冲突。"""

from itertools import combinations
from typing import Any

import sumolib
from mmarl.framework.core.env.plugins.core.events import EVENT_REGISTRY, EventSpec
from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybook, PLAYBOOK_REGISTRY, PlaybookSpec

from .events import DirectionalSurgeEvent, RoadSlowdownEvent, TemporaryLaneClosureEvent
from .params import DisturbanceParams, WindowParams

EVENT_REGISTRY.update({
    'sumo_directional_surge': DirectionalSurgeEvent,
    'sumo_road_slowdown': RoadSlowdownEvent,
    'sumo_temporary_lane_closure': TemporaryLaneClosureEvent,
})


class DisturbancePlaybook(BasePlaybook):
    def __init__(self, name: str, params: DisturbanceParams):
        super().__init__(name, params)
        self.config = params

    def get_events(self) -> list[EventSpec]:
        groups = [(self.config.surges, 'sumo_directional_surge'),
                  (self.config.slowdowns, 'sumo_road_slowdown'),
                  (self.config.closures, 'sumo_temporary_lane_closure')]
        return [EventSpec(p.name, impl, p) for group, impl in groups for p in group]

    def on_reset(self, env: Any, ctx: dict[str, Any]) -> None:
        # reset前仅检查静态配置，避免第一个事件已生效才发现后续配置错误。
        specs = self.get_events()
        names = [s.name for s in specs]
        if len(set(names)) != len(names):
            raise ValueError('Disturbance event names must be unique')
        for spec in specs:
            p = spec.params
            assert isinstance(p, WindowParams)
            for time in (p.start_s, p.end_s):
                if time > env.config.num_seconds or abs(time/env.config.delta_time-round(time/env.config.delta_time)) > 1e-8:
                    raise ValueError('Disturbance window must fit episode and align with delta_time')
        net = sumolib.net.readNet(env.config.net_file)
        for p in self.config.surges:
            edges = [net.getEdge(e) for e in p.route_edges]
            if any(not e.allows('passenger') for e in edges):
                raise ValueError('Surge route must permit passenger vehicles')
            for a, b in zip(edges, edges[1:]):
                if not any(c.getFromLane().allows('passenger') and c.getToLane().allows('passenger')
                           for c in a.getConnections(b)):
                    raise ValueError(f'Surge route is disconnected: {a.getID()} -> {b.getID()}')
        for p in self.config.slowdowns:
            edge = net.getEdge(p.edge_id)
            if edge.getFunction() == 'internal':
                raise ValueError('Slowdown must target an ordinary road')
        for p in self.config.closures:
            lane = net.getLane(p.lane_id)
            if not lane.allows('passenger'):
                raise ValueError('Closure must target a passenger lane')
            if sum(other.allows('passenger') for other in lane.getEdge().getLanes()) < 2:
                raise ValueError('Single-lane closure must leave another passenger lane on the road')
        for group, attribute in [(self.config.slowdowns, 'edge_id'), (self.config.closures, 'lane_id')]:
            for a, b in combinations(group, 2):
                if getattr(a, attribute) == getattr(b, attribute) and max(a.start_s, b.start_s) < min(a.end_s, b.end_s):
                    raise ValueError('Overlapping events cannot modify the same resource')


PLAYBOOK_REGISTRY['sumo_independent_disturbances'] = DisturbancePlaybook


def disturbance_spec(params: DisturbanceParams) -> PlaybookSpec:
    """每个环境使用一个组合容器；容器中的三个事件类型可独立为空。"""
    return PlaybookSpec('independent_disturbances', 'sumo_independent_disturbances', params)
