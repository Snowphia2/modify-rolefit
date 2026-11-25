"""SUMO传感适配器；仅此层识别车道、路线和TraCI，不选择动作。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast
import xml.etree.ElementTree as ET

from sumo_rl import SumoEnvironment


@dataclass(frozen=True)
class ApproachConfig:
    signal_id: str
    source_edge: str
    approach_edges: tuple[str, ...]
    connector_edges: tuple[str, str]
    signal_links: tuple[int, ...]


@dataclass(frozen=True)
class TrafficReading:
    time_s: float
    logical_halting: int
    source_pending: int
    served: bool

    @property
    def backlog(self) -> float:
        return float(self.logical_halting + self.source_pending)


class TelemetrySource(Protocol):
    def read(self) -> TrafficReading: ...


class SumoApproachSensor:
    def __init__(self, root: SumoEnvironment, network: Path, routes: Path,
                 approach: ApproachConfig, target_phase: int):
        self.root, self.approach = root, approach
        self.origins = {t.attrib['id']: t.attrib['from'] for t in ET.parse(routes).getroot().findall('trip')}
        net = ET.parse(network).getroot()
        edges = {edge.attrib['id']: edge for edge in net.findall('edge')}
        self.lanes = [lane.attrib['id'] for edge in approach.approach_edges
                      for lane in edges[edge].findall('lane') if lane.get('allow') != 'pedestrian']
        incoming, outgoing = approach.connector_edges
        self.lanes += [c.attrib['via'] for c in net.findall('connection')
                       if c.get('from') == incoming and c.get('to') == outgoing]
        target = root.traffic_signals[approach.signal_id].green_phases[target_phase].state
        if not all(target[index] in 'Gg' for index in approach.signal_links):
            raise ValueError('Configured target phase does not serve the approach')

    def read(self) -> TrafficReading:
        # TraCI连接由SUMO动态提供；在适配边界收敛其第三方类型。
        sumo = cast(Any, self.root.sumo)
        if sumo is None:
            raise RuntimeError('SUMO must be reset before telemetry sampling')
        vehicles = {v for lane in self.lanes for v in sumo.lane.getLastStepVehicleIDs(lane)}
        halted = sum(sumo.vehicle.getSpeed(vehicle) < .1 for vehicle in vehicles)
        pending = 0
        for vehicle in sumo.simulation.getPendingVehicles():
            origin = self.origins.get(vehicle)
            if origin is None:
                # 事件动态添加的需求不在原trip文件内；读取已到时车辆自身的路径，
                # 不读取未来出发计划，也不把未知来源静默排除在积压之外。
                route = sumo.vehicle.getRoute(vehicle)
                if not route:
                    raise ValueError(f'Pending vehicle has no origin route: {vehicle}')
                origin = route[0]
            pending += origin == self.approach.source_edge
        state = sumo.trafficlight.getRedYellowGreenState(self.approach.signal_id)
        return TrafficReading(self.root.sim_step, halted, pending,
                              any(state[index] in 'Gg' for index in self.approach.signal_links))
