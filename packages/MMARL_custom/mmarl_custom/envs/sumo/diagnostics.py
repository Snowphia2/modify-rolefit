"""只读诊断：逐秒实际信号/过线车辆、每10秒入口积压和车道接收状态。"""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import traci.constants as tc
from traci.exceptions import TraCIException

class TrafficDiagnostics:
    def __init__(self, env: Any, output: Path):
        self.env, self.output = env, output
        self.sumo = env.root_env.sumo
        self.trips = {t.attrib['id']: t.attrib for t in ET.parse(Path(env.config.route_file)).getroot().findall('trip')}
        self.net = ET.parse(Path(env.config.net_file)).getroot()
        self.edges = {e.attrib['id']: e for e in self.net.findall('edge') if e.get('function') != 'internal'}
        self.lane_edge = {lane.attrib['id']: edge for edge, e in self.edges.items() for lane in e.findall('lane')}
        self.lengths = {lane.attrib['id']: float(lane.attrib['length']) for e in self.edges.values() for lane in e.findall('lane')}
        self.origins = {t['from'] for t in self.trips.values()}
        self.requests = [0] * env.n_agents
        self.incoming = set()
        self.links = {}
        self.crossing = {}
        self.link_stats: dict[tuple[str, int], Counter] = defaultdict(Counter)
        self.red_run = Counter()
        self.previous_ids: dict[str, set[str]] = {}
        self.streams = []
        self.writers = {}
        self.pending_last = {}
        self.unknown_pending = set()
        self.pending_routes = {}
        for identity in env.agents:
            for index, group in enumerate(self.sumo.trafficlight.getControlledLinks(identity)):
                for inc, out, via in group:
                    self.incoming.add(inc)
                    self.links[(identity, index, inc, out)] = via
                    self.crossing[(inc, via or out)] = (identity, index)
        lanes = self.incoming | {k[3] for k in self.links} | {
            lane.attrib['id'] for edge in self.origins for lane in self.edges[edge].findall('lane')}
        self.lanes = sorted(lanes)
        for lane in self.lanes:
            self.sumo.lane.subscribe(lane, [tc.LAST_STEP_VEHICLE_NUMBER, tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
                                           tc.LAST_STEP_MEAN_SPEED, tc.LAST_STEP_OCCUPANCY,
                                           tc.LAST_STEP_VEHICLE_ID_LIST])
        self.states = {}
        self.phase_states = {a: [p.state for p in env.root_env.traffic_signals[a].green_phases] for a in env.agents}
        env.root_env.subscribe_substeps(self.substep)

    def write(self, filename: str, record: dict) -> None:
        if filename not in self.writers:
            stream = (self.output / filename).open('w', newline='')
            self.streams.append(stream)
            writer = csv.DictWriter(stream, fieldnames=list(record))
            writer.writeheader()
            self.writers[filename] = writer
        self.writers[filename].writerow(record)

    def request(self, actions: list[int]) -> None:
        self.requests = actions

    def substep(self) -> None:
        now = self.env.root_env.sim_step
        self.states = {a: self.sumo.trafficlight.getRedYellowGreenState(a) for a in self.env.agents}
        for i, identity in enumerate(self.env.agents):
            state = self.states[identity]
            phase = self.phase_states[identity].index(state) if state in self.phase_states[identity] else -1
            self.write('actual_phases.csv', dict(time=now, agent=i, signal_id=identity,
                                               requested_phase=self.requests[i], actual_green_phase=phase, state=state))
            for index, light in enumerate(state):
                key = identity, index
                stats = self.link_stats[key]
                stats['sampled_seconds'] += 1
                if light in 'Gg':
                    stats['green_seconds'] += 1
                    self.red_run[key] = 0
                else:
                    stats['non_green_seconds'] += 1
                    self.red_run[key] += 1
                    stats['max_consecutive_non_green_seconds'] = max(stats['max_consecutive_non_green_seconds'], self.red_run[key])
        values = self.sumo.lane.getAllSubscriptionResults()
        arrived = set(self.sumo.simulation.getArrivedIDList())
        for lane in self.incoming:
            current = set(values[lane][tc.LAST_STEP_VEHICLE_ID_LIST])
            for vehicle in self.previous_ids.get(lane, set()) - current:
                if vehicle in arrived:
                    continue
                # Lane changes are not stop-line crossings; accept only an
                # explicitly controlled via-lane (or direct outgoing lane).
                destination = self.sumo.vehicle.getLaneID(vehicle)
                link = self.crossing.get((lane, destination))
                if link is not None:
                    self.link_stats[link]['observed_crossings'] += 1
            self.previous_ids[lane] = current

    def sample(self) -> None:
        now = self.env.root_env.sim_step
        values = self.sumo.lane.getAllSubscriptionResults()
        pending = self.sumo.simulation.getPendingVehicles()
        by_origin: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for vehicle in pending:
            trip = self.trips.get(vehicle)
            if trip is None:
                self.unknown_pending.add(vehicle)
                continue
            delay = now - float(trip['depart'])
            by_origin[trip['from']].append((vehicle, delay))
            if vehicle not in self.pending_routes:
                try:
                    self.pending_routes[vehicle] = list(self.sumo.vehicle.getRoute(vehicle))
                except TraCIException:
                    self.pending_routes[vehicle] = []
        assert sum(len(v) for v in by_origin.values()) + len(set(pending) & self.unknown_pending) == len(pending)
        self.pending_last = {edge: [vehicle for vehicle, _ in ids] for edge, ids in by_origin.items()}
        self.write('pending_total.csv', dict(time=now, pending=len(pending)))
        for origin, vehicles in by_origin.items():
            self.write('pending_origins.csv', dict(time=now, origin_edge=origin, pending=len(vehicles),
                       max_depart_delay=max(delay for _, delay in vehicles),
                       mean_depart_delay=sum(delay for _, delay in vehicles)/len(vehicles),
                       vehicle_ids=json.dumps([v for v, _ in vehicles])))
        for lane in self.lanes:
            v = values[lane]
            number = int(v[tc.LAST_STEP_VEHICLE_NUMBER])
            halted = int(v[tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
            ids = v[tc.LAST_STEP_VEHICLE_ID_LIST]
            if not number and self.lane_edge[lane] not in by_origin:
                continue
            positions = {identity: self.sumo.vehicle.getLanePosition(identity) for identity in ids}
            self.write('lane_snapshots.csv', dict(time=now, lane=lane, edge=self.lane_edge[lane],
                vehicles=number, halting=halted, mean_speed=v[tc.LAST_STEP_MEAN_SPEED],
                occupancy_percent=v[tc.LAST_STEP_OCCUPANCY], length=self.lengths[lane],
                nearest_vehicle_to_start_m=min(positions.values(), default=-1),
                density_proxy=number*7.5/self.lengths[lane]))
            if lane not in self.incoming or not ids:
                continue
            head = max(positions, key=lambda key: positions[key])
            next_tls = self.sumo.vehicle.getNextTLS(head)
            if not next_tls:
                continue
            identity, index, distance, light = next_tls[0]
            candidates = [(a, idx, inc, out) for a, idx, inc, out in self.links
                          if a == identity and idx == index and inc == lane]
            for a, idx, inc, out in candidates:
                out_values = values[out]
                density = out_values[tc.LAST_STEP_VEHICLE_NUMBER]*7.5/self.lengths[out]
                speed = self.sumo.vehicle.getSpeed(head)
                condition = ('red_or_yellow' if light in 'rRyYu' else
                             'green_dense_receiver' if density >= .8 else
                             'permissive_green' if light == 'g' else 'green_other')
                self.write('head_vehicle_snapshots.csv', dict(time=now, signal_id=a, link_index=idx,
                    incoming_lane=inc, outgoing_lane=out, head_vehicle=head,
                    distance_to_signal_m=distance, head_speed=speed,
                    waiting_s=self.sumo.vehicle.getWaitingTime(head),
                    accumulated_waiting_s=self.sumo.vehicle.getAccumulatedWaitingTime(head),
                    light=light, incoming_halting=halted, outgoing_density_proxy=density,
                    outgoing_occupancy_percent=out_values[tc.LAST_STEP_OCCUPANCY],
                    observed_condition=condition))

    def close(self) -> None:
        self.env.root_env.unsubscribe_substeps(self.substep)
        for (identity, index, inc, out), via in self.links.items():
            self.write('movement_summary.csv', dict(signal_id=identity, link_index=index,
                incoming_lane=inc, outgoing_lane=out, via_lane=via, **{
                    field: self.link_stats[(identity, index)][field] for field in
                    ['sampled_seconds', 'green_seconds', 'non_green_seconds',
                     'max_consecutive_non_green_seconds', 'observed_crossings']}))
        (self.output / 'pending_final.json').write_text(json.dumps(self.pending_last, indent=2))
        (self.output / 'pending_vehicle_routes.json').write_text(json.dumps(self.pending_routes, indent=2))
        (self.output / 'diagnostic_metadata.json').write_text(json.dumps(dict(
            unknown_pending=sorted(self.unknown_pending), phase_sample_interval_s=1,
            lane_pending_sample_interval_s=10, density_proxy='vehicle_count*7.5/lane_length',
            phases='state after SUMO substep, before Python TrafficSignal.update',
            crossing='observed incoming-to-controlled-via transition; may miss multi-lane traversal within 1s',
            stopped_head_conditions='observational categories, not exact SUMO insertion failure reasons',
        ), indent=2))
        for stream in self.streams:
            stream.close()
