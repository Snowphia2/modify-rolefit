"""Immutable, validated scenario specifications. Times are physical seconds."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class EventSpec:
    event_id: str
    kind: Literal["three_phase_ground_fault", "load_z", "source_power", "line_trip", "source_trip", "wind_trip", "wind_power"]
    target: int
    on_s: float
    off_s: float | None = None
    amplitude: float = 0.0
    unit: str = "MW"
    clear_mode: str = "remove_fault_keep_lines"
    phase_resistance_ohm: float = .001
    ground_resistance_ohm: float = .01
    open_resistance_ohm: float = 1e6
    ramp_s: float = 0.

    def __post_init__(self) -> None:
        if self.kind not in {"three_phase_ground_fault", "load_z", "source_power", "line_trip", "source_trip", "wind_trip", "wind_power"}:
            raise ValueError(f"Unknown electrical event: {self.kind}")
        if not self.event_id or self.target < 1 or not math.isfinite(self.on_s) or self.on_s < 0:
            raise ValueError("Event identity, bus and on time must be valid")
        if self.off_s is not None and (not math.isfinite(self.off_s) or self.off_s <= self.on_s):
            raise ValueError("Event off time must follow on time")
        if not math.isfinite(self.amplitude):
            raise ValueError("Nonfinite event amplitude")
        if not math.isfinite(self.ramp_s) or self.ramp_s<0 or (self.kind!='wind_power' and self.ramp_s!=0):
            raise ValueError('A finite nonnegative ramp duration applies only to wind power')
        if self.kind=='wind_power':
            if type(self.target) is not int or not 1<=self.target<=8 or self.unit!='MW':
                raise ValueError('Wind power uses wind device index1-to8 and delta MW')
            if self.off_s is not None and self.off_s<=self.on_s+self.ramp_s:
                raise ValueError('Wind pulse must remain active after its ramp completes')
        if self.kind == "wind_trip":
            if type(self.target) is not int or not 1<=self.target<=8 or self.unit!='wind_index':
                raise ValueError('Wind trip uses a one-based wind device index and wind_index unit')
            if self.off_s is not None or self.amplitude!=0:
                raise ValueError('Wind trip is a permanent device exit; reconnection is not implemented')
        elif self.kind == "three_phase_ground_fault":
            if self.off_s is None:
                raise ValueError("A fault requires a clearing command")
            if not math.isfinite(self.phase_resistance_ohm) or self.phase_resistance_ohm <= 0:
                raise ValueError("Fault resistance must be positive")
            if not math.isfinite(self.ground_resistance_ohm) or self.ground_resistance_ohm < 0:
                raise ValueError("Ground resistance must be nonnegative")
        elif self.kind in {"load_z", "source_power"} and self.unit != "MW":
            raise ValueError("Power event amplitudes must be expressed in MW")
        elif self.kind in {"line_trip", "source_trip"}:
            if not math.isfinite(self.open_resistance_ohm) or self.open_resistance_ohm <= 0:
                raise ValueError("Open contact resistance must be finite and positive")
            if self.kind == "line_trip" and self.unit != "branch_index":
                raise ValueError("Line event target uses an explicit one-based branch index")


@dataclass(frozen=True)
class TaskSpec:
    mode: Literal["synchronize", "rated_frequency", "survival"] = "synchronize"
    end_s: float = 40.
    confirmation_s: float = 2.
    spread_hz: float = .01
    oscillation_hz: float = .01
    angle_change_deg: float = .5
    rated_error_hz: float = .05
    reference_hz: float = 60.
    safety_frequency_error_hz: float | None = None
    safety_current_rms_a: float | None = None
    safety_min_voltage_v: float | None = None
    allow_fault_low_voltage: bool = True

    def __post_init__(self) -> None:
        if self.mode not in {"synchronize", "rated_frequency", "survival"}:
            raise ValueError("Unknown task mode")
        values = (self.end_s, self.confirmation_s, self.spread_hz, self.oscillation_hz,
                  self.angle_change_deg, self.rated_error_hz, self.reference_hz)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Task limits must be finite and positive")
        if self.confirmation_s > self.end_s:
            raise ValueError("Confirmation window exceeds the episode")
        for value in (self.safety_frequency_error_hz, self.safety_current_rms_a, self.safety_min_voltage_v):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError("Optional research safety limits must be finite and positive")


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    map_id: Literal["GRID39-A10", "GRID118-A54", "GRID33-K2", "GRID33-K2-TIE", "GRID39-K5", "GRID9-G4", "GRID39-Y8", "WEAKGRID-Y2", "WEAKGRID-Y4", "WEAKGRID-Y8"]
    events: tuple[EventSpec, ...] = ()
    task: TaskSpec = field(default_factory=TaskSpec)
    decision_s: float = .01
    integration_s: float = .001
    initialization: str = "map_default"
    provenance: str = "bench_extension"
    assumptions: tuple[str, ...] = ()
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1 or not self.scenario_id:
            raise ValueError("Invalid scenario version or identity")
        if self.map_id not in {"GRID39-A10", "GRID118-A54", "GRID33-K2", "GRID33-K2-TIE", "GRID39-K5", "GRID9-G4", "GRID39-Y8", "WEAKGRID-Y2", "WEAKGRID-Y4", "WEAKGRID-Y8"}:
            raise ValueError("Map is not implemented")
        if self.map_id in {'GRID39-K5','GRID9-G4'} and self.initialization!='declared_limits_prepared':
            raise ValueError('Mixed39 executable map requires explicit declared_limits_prepared initialization')
        if self.map_id.startswith('WEAKGRID'):
            from .weak_grid import parse_initialization
            parse_initialization(self.initialization)
        if self.map_id!='GRID39-Y8' and any(e.kind in {'wind_trip','wind_power'} for e in self.events):
            raise ValueError('Wind events are supported only on the declared wind39 map')
        if self.map_id=='GRID39-Y8' and self.initialization!='wind39_declared_pll_prepared':
            raise ValueError('GRID39-Y8 registration requires wind39_declared_pll_prepared initialization')
        if any(not math.isfinite(v) or v <= 0 for v in (self.decision_s, self.integration_s)):
            raise ValueError("Integration and decision times must be positive")
        if self.integration_s > self.decision_s:
            raise ValueError("Integration step exceeds decision period")
        for value in (self.decision_s/self.integration_s, self.task.end_s/self.decision_s):
            if abs(value-round(value)) > 1e-7:
                raise ValueError("Period and end time must align to integration/decision grids")
        if len({e.event_id for e in self.events}) != len(self.events):
            raise ValueError("Duplicate event identities")
        for event in self.events:
            if event.on_s >= self.task.end_s or (event.off_s is not None and event.off_s > self.task.end_s):
                raise ValueError("Event occurs outside the episode")

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def digest(self) -> str:
        encoded = json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode()
        return hashlib.sha256(encoded).hexdigest()

    @property
    def physical_digest(self) -> str:
        """Identity independent of labels, numerical step and method sampling."""
        raw = self.to_dict()
        for field in ("scenario_id", "provenance", "assumptions", "integration_s", "decision_s"):
            raw.pop(field)
        return hashlib.sha256(json.dumps(raw, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @property
    def split_digest(self) -> str:
        """Electrical-equivalence key for avoiding cross-split leakage.

        Evaluation horizons, normal-region thresholds, event labels, list order
        and numerical precision do not create a new electrical scenario.
        The older physical_digest remains the recorded FMU contract hash.
        """
        raw = self.to_dict()
        for field in ("scenario_id", "provenance", "assumptions", "integration_s", "decision_s", "task", "schema_version"):
            raw.pop(field)
        events = []
        for event in self.events:
            item = dict(kind=event.kind, target=int(event.target), on_s=float(event.on_s),
                        off_s=float(event.off_s) if event.off_s is not None else None)
            if event.kind in {"load_z", "source_power"}:
                item["amplitude_mw"] = float(event.amplitude)
            elif event.kind == "three_phase_ground_fault":
                item.update(clear_mode=event.clear_mode,
                            phase_resistance_ohm=float(event.phase_resistance_ohm),
                            ground_resistance_ohm=float(event.ground_resistance_ohm))
            else:
                item["open_resistance_ohm"] = float(event.open_resistance_ohm)
            events.append(item)
        raw["events"] = sorted(events, key=lambda e: json.dumps(e, sort_keys=True))
        return hashlib.sha256(json.dumps(raw, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @classmethod
    def from_dict(cls, value: dict) -> ScenarioSpec:
        raw = dict(value)
        raw["events"] = tuple(EventSpec(**e) for e in raw.get("events", ()))
        raw["task"] = TaskSpec(**raw.get("task", {}))
        raw["assumptions"] = tuple(raw.get("assumptions", ()))
        return cls(**raw)

    @classmethod
    def read(cls, path: str | Path) -> ScenarioSpec:
        return cls.from_dict(json.loads(Path(path).read_text()))
