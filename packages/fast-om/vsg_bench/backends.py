"""Existing full-state electrical models, with explicit capability rejection."""
from __future__ import annotations

import numpy as np
from .specs import ScenarioSpec


class UnsupportedScenario(ValueError):
    pass


class ElectricalBackend:
    """One-scenario adapter; preserves the original plant and baseline parameters."""

    def __init__(self, scenario: ScenarioSpec, n_envs: int = 1):
        self.scenario = scenario
        if scenario.map_id in {'GRID39-K5','GRID9-G4'} or scenario.map_id.startswith('WEAKGRID'):
            raise UnsupportedScenario('Executable mixed39 currently requires the explicit EnvPool backend')
        if scenario.map_id in {"GRID33-K2", "GRID33-K2-TIE"}:
            from .grid33 import Plant33
            self.plant = Plant33(scenario, n_envs)
            c = self.plant.circuit
            self.control_indices = c.control_indices
            self.n_agents, self.n_sources = len(c.control_indices), c.ng
            self.baseline = np.stack([c.baseline_M[c.control_indices], c.baseline_D[c.control_indices]], axis=-1)
            self.voltage_base_v = c.vref
            self.initialization = "power_flow_steady_33_two_VSG_fixed_frequency_external_grid"
            self.duration = 0.
            self.active_agents = np.ones(self.n_agents, bool)
            self.map_manifest = c.manifest()
            return
        faults = [e for e in scenario.events if e.kind == "three_phase_ground_fault"]
        if len(faults) > 1:
            raise UnsupportedScenario("Adapter supports at most one fault")
        if scenario.map_id == "GRID39-A10" and len(faults) != len(scenario.events):
            raise UnsupportedScenario("39 adapter supports zero or one fault only")
        event = faults[0] if faults else None
        if event:
            if (event.phase_resistance_ohm != .001 or event.ground_resistance_ohm != .01
                    or event.clear_mode != "remove_fault_keep_lines"):
                raise UnsupportedScenario("Existing plant has fixed fault impedance and no line trip")
            for instant in (event.on_s, event.off_s):
                if abs(instant*10000-round(instant*10000)) > 1e-7:
                    raise UnsupportedScenario("Fault timing must align to the 100us contact clock")
        fault_on = event.on_s if event else 10.
        if scenario.initialization != "map_default":
            raise UnsupportedScenario("Alternative initialization is not yet implemented")
        if scenario.map_id == "GRID39-A10":
            if event and event.target != 31:
                raise UnsupportedScenario("39-model fault matrices are specific to bus31")
            from openmodelica_vsg.marl.fault_plant import FaultPlant
            self.plant = FaultPlant(n_envs, h=scenario.integration_s,
                                    dt=scenario.decision_s, fault_on=fault_on)
            self.initialization = "source_startup_candidate"
        else:
            from .events118 import EventPlant118
            self.plant = EventPlant118(scenario.events, n_envs=n_envs, h=scenario.integration_s,
                                    dt=scenario.decision_s, fault_on=fault_on,
                                    fault_buses=(event.target if event else 69,))
            self.initialization = "power_flow_steady_all_vsg_Z0_equals_Z1"
        self.n_agents = len(self.plant.baseline_M)
        self.n_sources = self.n_agents
        self.control_indices = np.arange(self.n_agents)
        self.voltage_base_v = 22000.
        self.baseline = np.stack([self.plant.baseline_M, self.plant.baseline_D], axis=-1)
        self.duration = event.off_s-event.on_s if event else 0.
        self.active_agents = np.ones(self.n_agents, bool)

    def reset(self) -> dict:
        return self._meters(self.plant.reset(durations=self.duration))

    def _meters(self, signals: dict) -> dict:
        if self.scenario.map_id in {"GRID33-K2", "GRID33-K2-TIE"}:
            self.active_agents = signals["active_agents"][0, self.control_indices].copy()
            return signals
        if self.scenario.map_id == "GRID118-A54":
            from openmodelica_vsg.ieee118.network import BASE, VREF
            current = self.plant._physical(self.plant.x, self.plant.time).reshape(self.plant.n_envs, -1, 3)
            current = current[:, self.plant.circuit.gen_index]*np.sqrt(2/3)*BASE/VREF
        else:
            current = np.empty((self.plant.n_envs, self.n_agents, 3))
            u = self.plant._source_voltage(self.plant.theta)
            for mask in np.unique(self.plant.mask):
                ids = np.flatnonzero(self.plant.mask == mask)
                net = self.plant.networks[int(mask), self.plant.h]
                y = ((self.plant.x[ids]-net.x0)@net.c[net.current_index].T
                     +(u[ids]-net.u0)@net.d[net.current_index].T+net.y0[net.current_index])
                current[ids] = y.reshape(-1, self.n_agents, 3)
        signals["source_current_rms_a"] = np.sqrt(np.mean(current**2, axis=-1))
        signals["source_current_peak_a"] = np.abs(current).max(axis=-1)
        signals["fault_active"] = np.asarray(self.plant.mask != 0)
        self.active_agents = np.ones(self.n_agents, bool)
        if self.scenario.map_id == "GRID118-A54":
            for event in self.plant.switch_events:
                if event.kind == "source_trip" and event.event_id in self.plant.active_events:
                    self.active_agents[self.plant.circuit.gen_buses == event.target-1] = False
        signals["active_agents"] = np.broadcast_to(self.active_agents, (self.plant.n_envs, self.n_agents)).copy()
        return signals

    def advance(self, parameters: np.ndarray) -> dict:
        params = np.asarray(parameters)
        expected = (self.plant.n_envs, self.n_agents, 2)
        if params.shape != expected:
            raise ValueError(f"Expected physical M/D shape {expected}")
        params = np.where(self.active_agents[None, :, None], params, self.baseline[None])
        self.applied_parameters = params.copy()
        if self.scenario.map_id in {"GRID33-K2", "GRID33-K2-TIE"}:
            c = self.plant.circuit
            full = np.broadcast_to(np.stack([c.baseline_M, c.baseline_D], axis=-1), (self.plant.n_envs, c.ng, 2)).copy()
            full[:, self.control_indices] = params
            signals = self._meters(self.plant.step(full[..., 0], full[..., 1]))
            if any(not np.isfinite(x).all() for x in signals.values()):
                raise FloatingPointError("Invalid 33 electrical transition")
            return signals
        original_dt = self.plant.dt
        finish = float(self.plant.time[0])+original_dt
        boundaries = sorted({instant for event in self.scenario.events
                             for instant in (event.on_s, event.off_s)
                             if instant is not None and self.plant.time[0]+1e-9 < instant < finish-1e-9})
        try:
            for boundary in [*boundaries, finish]:
                self.plant.dt = boundary-float(self.plant.time[0])
                # An exit between decision samples changes actuator eligibility
                # at the electrical event, including the remaining subinterval.
                live = self.plant.operating_mask() if self.scenario.map_id == "GRID118-A54" else self.active_agents
                segment_params = np.where(live[None, :, None], params, self.baseline[None])
                signals = self.plant.step(segment_params[..., 0], segment_params[..., 1])
                # Apply changes at the exact endpoint so the successor is post-event.
                self.plant._events()
            signals = self.plant.observe()
        finally:
            self.plant.dt = original_dt
        signals = self._meters(signals)
        if any(not np.isfinite(x).all() for x in signals.values()):
            raise FloatingPointError("Invalid electrical transition")
        return signals

    def event_log(self) -> list[dict]:
        records = []
        for event in self.scenario.events:
            if event.kind != "three_phase_ground_fault":
                continue
            for slot in range(self.plant.n_envs):
                records.append(dict(event_id=event.event_id, slot=slot, target=event.target,
                                    on_s=event.on_s, clear_command_s=event.off_s,
                                    actual_open_s=self.plant.actual_open[slot].tolist()))
        return records + getattr(self.plant, "actual_log", [])
