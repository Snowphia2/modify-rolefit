"""将本路口信号结构及本地检测区域转换成统一LLM输入。"""

from collections import defaultdict, deque
import heapq
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import sumolib


class LocalTrafficObserver:
    def __init__(self, env: Any, max_upstream_m: float = 300):
        if max_upstream_m <= 0:
            raise ValueError('Local detector distance must be positive')
        self.env = env
        self.max_upstream_m = max_upstream_m
        net = sumolib.net.readNet(env.config.net_file, withInternal=True)
        self.lane_edge = {lane.getID(): edge.getID() for edge in net.getEdges(withInternal=True) for lane in edge.getLanes()}
        motor = {lane.getID() for edge in net.getEdges(withInternal=True) for lane in edge.getLanes()
                 if lane.allows('passenger') or lane.allows('bus')}
        self.lengths = {lane.getID(): lane.getLength() for edge in net.getEdges(withInternal=True) for lane in edge.getLanes()}
        xml = ET.parse(Path(env.config.net_file)).getroot()
        parents: dict[str, set[str]] = defaultdict(set)
        barriers, self.turns = set(), {}
        for c in xml.findall('connection'):
            a, b = f'{c.attrib["from"]}_{c.attrib["fromLane"]}', f'{c.attrib["to"]}_{c.attrib["toLane"]}'
            self.turns[(a, b)] = c.get('dir', 'unknown')
            if c.get('via'):
                via = c.attrib['via']
                parents[via].add(a)
                parents[b].add(via)
                if c.get('tl') in env.agents:
                    barriers.add(via)
            else:
                parents[b].add(a)
        self.links = {signal: env.root_env.sumo.trafficlight.getControlledLinks(signal) for signal in env.agents}
        self.movement_owner = {}
        controlled = {v[0] for links in self.links.values() for link in links for v in link if v[0] in motor}
        self.logical_lanes = {}
        self.distances = {}
        self.local_connections = {}
        for signal in env.agents:
            roots = {v[0] for link in self.links[signal] for v in link if v[0] in motor}
            frontier = [(0., lane) for lane in roots]
            heapq.heapify(frontier)
            distances = {}
            while frontier:
                distance, lane = heapq.heappop(frontier)
                if lane in distances or distance > max_upstream_m or lane not in motor or lane in barriers or lane in controlled-roots:
                    continue
                distances[lane] = distance
                for parent in parents[lane]:
                    heapq.heappush(frontier, (distance+self.lengths[lane], parent))
            seen = set(distances)
            self.distances[signal] = distances
            self.logical_lanes[signal] = seen
            self.local_connections[signal] = [dict(from_lane=a, to_lane=b)
                for b, sources in parents.items() for a in sources if a in seen and b in seen]
            for link in self.links[signal]:
                for a, b, _ in link:
                    if a in motor:
                        self.movement_owner[(self.lane_edge[a], self.lane_edge[b])] = signal
        self.history: dict[str, deque[dict[str, Any]]] = {signal: deque(maxlen=5) for signal in env.agents}

    def owner(self, route: tuple[str, ...], index: int = 0) -> str | None:
        movement = self.first_movement(route, index)
        return movement[0] if movement else None

    def first_movement(self, route: tuple[str, ...], index: int = 0) -> tuple[str, str, str] | None:
        for a, b in zip(route[max(index, 0):], route[max(index, 0)+1:]):
            signal = self.movement_owner.get((a, b))
            if signal is not None:
                return signal, a, b
        return None

    def sample(self, proposals: list[int], available: list[Any]) -> list[dict[str, Any]]:
        root, sumo = self.env.root_env, self.env.root_env.sumo
        watched = {lane for lanes in self.logical_lanes.values() for lane in lanes}
        queued: dict[str, dict[str, int]] = {s: defaultdict(int) for s in self.env.agents}
        vehicle_lanes = {v: lane for lane in sorted(watched) for v in sumo.lane.getLastStepVehicleIDs(lane)}
        for vehicle, lane in vehicle_lanes.items():
            if sumo.vehicle.getSpeed(vehicle) >= .1:
                continue
            signal = self.owner(tuple(sumo.vehicle.getRoute(vehicle)), sumo.vehicle.getRouteIndex(vehicle))
            if signal is not None and lane in self.logical_lanes[signal]:
                distance = self.distances[signal][lane]+self.lengths[lane]-sumo.vehicle.getLanePosition(vehicle)
                if distance <= self.max_upstream_m:
                    queued[signal][lane] += 1
        pending = dict.fromkeys(self.env.agents, 0)
        pending_movements: dict[str, dict[tuple[str, str], int]] = {s: defaultdict(int) for s in self.env.agents}
        for vehicle in sumo.simulation.getPendingVehicles():
            route = tuple(sumo.vehicle.getRoute(vehicle))
            if not route:
                raise ValueError(f'Pending vehicle has no route: {vehicle}')
            movement = self.first_movement(route)
            if movement is not None:
                signal, a, b = movement
                source = route[0]
                covered = any(self.lane_edge[lane] == source and self.distances[signal][lane]+self.lengths[lane] <= self.max_upstream_m
                              for lane in self.logical_lanes[signal])
                if not covered:
                    continue
                pending[signal] += 1
                pending_movements[signal][(a, b)] += 1
        observations = []
        for i, signal in enumerate(self.env.agents):
            ts = root.traffic_signals[signal]
            legal = [p for p in range(ts.num_green_phases) if available[i][p] == 1]
            phase_options = []
            for p in legal:
                movements = [dict(incoming_lane=a, outgoing_lane=b, incoming_edge=self.lane_edge[a],
                                  outgoing_edge=self.lane_edge[b], turn=self.turns.get((a,b), 'unknown'))
                             for k, link in enumerate(self.links[signal]) if ts.green_phases[p].state[k] in 'Gg'
                             for a,b,_ in link if a in self.logical_lanes[signal]]
                phase_options.append(dict(phase_id=p, movements=movements))
            local = dict(time_s=root.sim_step,
                         halting_by_lane=dict(sorted(queued[signal].items())),
                         already_due_pending=pending[signal],
                         pending_by_movement=[dict(incoming_edge=a, outgoing_edge=b, vehicles=n)
                                              for (a, b), n in sorted(pending_movements[signal].items())])
            self.history[signal].append(local)
            observations.append(dict(signal_id=signal, legal_phase_ids=legal, phase_options=phase_options,
                current_phase=int(ts.green_phase), time_since_phase_change_s=ts.time_since_last_phase_change,
                ippo_proposal=int(proposals[i]), local_history=list(self.history[signal]),
                local_lane_connections=self.local_connections[signal],
                measured_lanes=sorted(self.logical_lanes[signal]), max_upstream_m=self.max_upstream_m,
                unlisted_measured_lane_halting=0,
                local_exit_density=dict(zip(ts.out_lanes, ts.get_out_lanes_density(), strict=True)),
                future_demand_provided=False, forecasts=None))
        return observations
