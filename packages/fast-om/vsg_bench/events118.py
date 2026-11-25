"""118-grid step/pulse events in the existing three-phase descriptor circuit.

Loads change conductance matched at the original power-flow voltage. MW means
nominal additional consumption, never a constant-PQ claim. No electrical state
is reset at switching. All slots use the same deterministic event sequence.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import diags

from openmodelica_vsg.ieee118.network import BASE, ZREF
from openmodelica_vsg.ieee118.plant import FaultPlant
from .specs import EventSpec


class EventPlant118(FaultPlant):
    def __init__(self, events: tuple[EventSpec, ...], **kwargs):
        self.power_events = tuple(e for e in events if e.kind in {"load_z", "source_power"})
        self.switch_events = tuple(e for e in events if e.kind in {"line_trip", "source_trip"})
        self.electrical_events = self.power_events+self.switch_events
        self.active_events: set[str] = set()
        super().__init__(**kwargs)
        self.base_k = self.circuit.k.copy()
        self.base_pset = self.pset_w.copy()
        self.pset_w = self.base_pset.copy()
        self.actual_log: list[dict] = []
        for e in self.electrical_events:
            if e.kind == "line_trip":
                if not 1 <= e.target <= self.circuit.nl:
                    raise ValueError("Line event target is not an existing branch")
                closed = self.circuit.case["branch"][e.target-1, 2]*ZREF
                if e.open_resistance_ohm <= closed:
                    raise ValueError("Open resistance must exceed original series resistance")
            elif not 1 <= e.target <= 118:
                raise ValueError("118-grid event bus is out of range")
            if e.kind in {"source_power", "source_trip"} and e.target-1 not in self.circuit.gen_buses:
                raise ValueError("Source event must target a VSG bus")
            if e.kind == "source_trip" and (e.off_s is not None or e.open_resistance_ohm <= .01):
                raise ValueError("Source exit is permanent; reconnect requires qualified synchronization logic")
        self.reset()

    def reset(self, indices=None, durations=None):
        if indices is not None:
            raise ValueError("EventPlant118 uses synchronized whole-batch resets")
        self.operating_first_slip = np.full(self.n_envs, -1.)
        self.operating_max_slip = np.zeros(self.n_envs)
        if hasattr(self, "base_k"):
            self.circuit.k = self.base_k.copy()
            self.pset_w = self.base_pset.copy()
            self._cache.clear()
            self.active_events.clear()
            self.actual_log.clear()
        return super().reset(indices, durations)

    def operating_mask(self) -> np.ndarray:
        mask = np.ones(self.ng, bool)
        for event in self.switch_events:
            if event.kind == "source_trip" and event.event_id in self.active_events:
                mask[self.circuit.gen_buses == event.target-1] = False
        if not mask.any():
            raise ValueError("No operating sources remain")
        return mask

    def _observe_operating_slip(self) -> None:
        if not hasattr(self, "ref_theta"):
            return
        mask = self.operating_mask()
        displacement = (self.theta-self.ref_theta)[:, mask]
        spread = np.ptp(displacement, axis=1)
        self.operating_max_slip = np.maximum(self.operating_max_slip, spread)
        new = (spread >= 2*np.pi)&(self.operating_first_slip < 0)
        self.operating_first_slip[new] = self.time[new]
        # Parent reports all computational oscillators; retired source rotors
        # must not create a fictitious synchronism failure in the active grid.
        self.first_slip = self.operating_first_slip.copy()
        self.max_slip = self.operating_max_slip.copy()

    def observe(self):
        self._observe_operating_slip()
        return super().observe()

    def _events(self):
        super()._events()
        self._observe_operating_slip()
        if not hasattr(self, "base_k") or not self.electrical_events:
            return
        if np.ptp(self.time) > 1e-8:
            raise RuntimeError("Power-event slots must advance synchronously")
        now = float(self.time[0])
        active = {e.event_id for e in self.electrical_events
                  if now >= e.on_s-1e-9 and (e.off_s is None or now < e.off_s-1e-9)}
        if active == self.active_events:
            return
        delta_g = np.zeros(118)
        open_diagonal = np.zeros(self.circuit.nx)
        power = self.base_pset.copy()
        for event in self.electrical_events:
            if event.event_id not in active:
                continue
            if event.kind == "load_z":
                delta_g[event.target-1] += event.amplitude*1e6/BASE/abs(self.circuit.v0[event.target-1])**2
            elif event.kind == "source_power":
                index = np.flatnonzero(self.circuit.gen_buses == event.target-1)[0]
                power[index] += event.amplitude*1e6
            elif event.kind == "line_trip":
                row = 118+event.target-1
                closed_r = self.circuit.case["branch"][event.target-1, 2]
                open_diagonal[3*row:3*row+3] -= event.open_resistance_ohm/ZREF-closed_r
            elif event.kind == "source_trip":
                index = np.flatnonzero(self.circuit.gen_buses == event.target-1)[0]
                row = self.circuit.gen_index[index]
                # Finite resistive contact: retain inductor energy/state and
                # dissipate it; no instantaneous current reset or infinite-R.
                open_diagonal[3*row:3*row+3] -= (event.open_resistance_ohm-.01)/ZREF
                power[index] = 0.
        # Do not make a negative physical load by stacking reduction events.
        demand_g = self.circuit.case["bus"][:, 2]/100/abs(self.circuit.v0)**2
        if np.any(demand_g+delta_g < -1e-10):
            raise ValueError("Load reduction exceeds the original demand")
        diagonal = np.zeros(self.circuit.nx)
        diagonal[:118*3] = np.repeat(-delta_g, 3)
        self.circuit.k = self.base_k+diags(diagonal+open_diagonal, format="csc")
        self.pset_w = power
        self._cache.clear()
        for event in self.electrical_events:
            before, after = event.event_id in self.active_events, event.event_id in active
            if before != after:
                self.actual_log.append(dict(event_id=event.event_id, kind=event.kind,
                                            target=event.target, time_s=now,
                                            active=after, nominal_delta_mw=event.amplitude if after else 0.,
                                            contact_mode="finite_series_resistance" if event.kind in {"line_trip", "source_trip"} else None,
                                            open_resistance_ohm=event.open_resistance_ohm if event.kind in {"line_trip", "source_trip"} else None))
        self.active_events = active
