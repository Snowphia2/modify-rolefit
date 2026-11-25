"""IEEE39 角色场景筛选、候选复跑和单机 M/D 干预。"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import FAST_OM_DIR, OUTPUT_ROOT, REWARD_METHODS, SCENARIO_PATH

if __name__ == "__main__":
    sys.path.insert(0, str(FAST_OM_DIR))

from openmodelica_vsg.marl.build_fault import OUT
from openmodelica_vsg.marl.fault_plant import FaultPlant
from vsg_bench import evaluate as evaluation
from vsg_bench.backends import ElectricalBackend
from vsg_bench.controllers import FixedController
from vsg_bench.envpool39 import source_slots
from vsg_bench.specs import EventSpec, ScenarioSpec

BUS16 = OUTPUT_ROOT / "frozen_eval_v1" / "bus16_matrices"


def scenarios() -> dict[str, ScenarioSpec]:
    original = ScenarioSpec.read(SCENARIO_PATH)
    fault = original.events[0]

    def short(bus: int, ms: int) -> EventSpec:
        return replace(fault, event_id=f"fault{bus}_{ms}", target=bus, off_s=10 + ms / 1000)

    def power(bus: int, mw: float, on: float = 10.) -> EventSpec:
        return EventSpec(f"p{bus}_{mw:+g}", "source_power", bus, on, on + 2., amplitude=mw)

    events = {"normal": ()}
    events.update({f"fault{bus}_{ms}": (short(bus, ms),) for bus in (31, 16) for ms in (50, 120)})
    events.update({
        f"power{bus}_{direction}": (power(bus, sign * 80.),)
        for bus in (35, 32) for direction, sign in (("up", 1), ("down", -1))
    })
    events.update({
        "fault16_power35_simultaneous": (short(16, 50), power(35, -80.)),
        "fault16_power35_delayed": (short(16, 50), power(35, -80., 10.30)),
        "fault31_power32_delayed": (short(31, 50), power(32, -80., 10.30)),
    })
    return {name: replace(original, scenario_id=name, events=value, provenance="work2_role_screen_v1")
            for name, value in events.items()}


class StudyPlant(FaultPlant):
    def __init__(self, spec: ScenarioSpec, matrices: Path, fault: EventSpec | None) -> None:
        super().__init__(1, h=spec.integration_s, dt=spec.decision_s, matrices_dir=matrices,
                         fault_on=fault.on_s if fault else 10.)
        manifest = json.loads((matrices / "manifest.json").read_text())
        if fault is not None and manifest.get("fault_bus", 31) != fault.target:
            raise ValueError("Fault location does not match the matrix manifest")
        names = next(iter(self.networks.values())).output_names
        self.fault_node_output[:] = [
            names.index(f"nodeVoltage[{index + 1}]") for index in manifest["fault_node_indices"]
        ]
        self.initial_pset = self.pset_w.copy()
        slots = source_slots()
        self.commands = [(e, slots[e.target]) for e in spec.events if e.kind == "source_power"]
        self.active_commands: set[str] = set()
        self.actual_log: list[dict] = []

    def _events(self) -> None:
        super()._events()
        now = float(self.time[0])
        self.pset_w[:] = self.initial_pset
        for event, slot in self.commands:
            enabled = now >= event.on_s - 1e-9 and (event.off_s is None or now < event.off_s - 1e-9)
            if enabled:
                self.pset_w[slot] += event.amplitude * 1e6
            if enabled != (event.event_id in self.active_commands):
                self.actual_log.append(dict(event_id=event.event_id, target=event.target,
                                            amplitude_mw=event.amplitude, time_s=now, active=enabled))
                if enabled:
                    self.active_commands.add(event.event_id)
                else:
                    self.active_commands.remove(event.event_id)


@dataclass(frozen=True)
class Intervention:
    slot: int
    start_s: float
    stop_s: float
    factor: float
    parameter: str = "d"


class StudyBackend(ElectricalBackend):
    def __init__(self, spec: ScenarioSpec, intervention: Intervention | None, matrices: Path | None = None) -> None:
        super().__init__(replace(spec, events=()))
        fault = next((e for e in spec.events if e.kind == "three_phase_ground_fault"), None)
        self.plant = StudyPlant(spec, matrices or (BUS16 if fault and fault.target == 16 else OUT), fault)
        self.baseline = np.stack([self.plant.baseline_M, self.plant.baseline_D], axis=-1)
        self.scenario = spec
        self.duration = fault.off_s - fault.on_s if fault and fault.off_s is not None else 0.
        self.intervention = intervention

    def advance(self, parameters: np.ndarray) -> dict:
        test = self.intervention
        if test and test.start_s - 1e-9 <= float(self.plant.time[0]) < test.stop_s - 1e-9:
            parameters = parameters.copy()
            parameters[:, test.slot, ("m", "d").index(test.parameter)] *= test.factor
        return super().advance(parameters)


def evaluate_case(case: str, method: str, out: Path, intervention: Intervention | None = None) -> None:
    spec = scenarios()[case]
    checkpoint = None
    if method in REWARD_METHODS:
        checkpoint, = sorted((OUTPUT_ROOT / method).glob("*/checkpoint.pt"))
    output = out / case / method
    factor = 4. if method == "fixed_max" else 1.
    with patch.object(evaluation, "ElectricalBackend", lambda spec: StudyBackend(spec, intervention)):
        evaluation.evaluate(spec, FixedController(m_factor=factor, d_factor=factor), output, checkpoint)
    if intervention:
        (output / "intervention.json").write_text(json.dumps(vars(intervention), indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=tuple(scenarios()), default=list(scenarios()))
    parser.add_argument("--methods", nargs="+", choices=("fixed", "fixed_max", *REWARD_METHODS), default=["fixed"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_case, case, method, args.out): (case, method)
                   for case in args.cases for method in args.methods}
        for future in as_completed(futures):
            future.result()
            print(*futures[future], flush=True)


if __name__ == "__main__":
    main()
