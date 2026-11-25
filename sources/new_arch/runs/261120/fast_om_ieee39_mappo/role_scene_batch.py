"""扩展 IEEE39 扰动筛选。沿用现有故障矩阵生成与冻结评估接口。"""

from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from config import OUTPUT_ROOT

from role_scene_sweep import BUS16, OUT, StudyBackend, evaluation, scenarios
from vsg_bench.controllers import FixedController
from vsg_bench.specs import EventSpec, ScenarioSpec

FAULT_BUSES = (4, 8, 14, 21, 26, 30, 35, 39)
ROOT = OUTPUT_ROOT / "role_scene_batch_v2"
PREVIOUS = OUTPUT_ROOT / "role_scene_screen_v1"


def batch_cases() -> dict[str, ScenarioSpec]:
    original = scenarios()
    template = original["fault31_50"]

    def fault(bus: int, ms: int) -> EventSpec:
        return replace(template.events[0], event_id=f"fault{bus}_{ms}", target=bus, off_s=10 + ms / 1000)

    def pulse(bus: int, mw: float, start: float = 10., duration: float = 2.) -> EventSpec:
        return EventSpec(f"p{bus}_{mw:+g}", "source_power", bus, start, start + duration, amplitude=mw)

    def case(name: str, *events: EventSpec, end_s: float = 20.) -> ScenarioSpec:
        return replace(template, scenario_id=name, events=events, task=replace(template.task, end_s=end_s),
                       provenance="work2_role_screen_v2")

    cases = original.copy()
    for bus in FAULT_BUSES:
        for ms in (50, 120):
            name = f"fault{bus}_{ms}"
            cases[name] = case(name, fault(bus, ms))
    for bus in (8, 14, 26, 39):
        name = f"fault{bus}_250"
        cases[name] = case(name, fault(bus, 250))
    for bus in (21, 24, 30, 38):
        for direction, mw in (("up", 80.), ("down", -80.)):
            name = f"power{bus}_{direction}"
            cases[name] = case(name, pulse(bus, mw))
    for bus, power_bus in zip(FAULT_BUSES, (35, 32, 30, 38, 24, 32, 21, 35), strict=True):
        for variant, mw, delay in (("down_delayed", -80., .3), ("up_simultaneous", 80., 0.)):
            name = f"fault{bus}_power{power_bus}_{variant}"
            cases[name] = case(name, fault(bus, 50), pulse(power_bus, mw, 10 + delay))
    cases.update({
        "normal_long": case("normal_long", end_s=60.),
        "fault14_long": case("fault14_long", fault(14, 120), end_s=60.),
        "power32_down_long": case("power32_down_long", pulse(32, -80., duration=20.), end_s=60.),
        "power35_up_long": case("power35_up_long", pulse(35, 80., duration=20.), end_s=60.),
        "fault16_power35_down_long": case("fault16_power35_down_long", fault(16, 50),
                                        pulse(35, -80., 10.3, 20.), end_s=60.),
        "fault26_power24_down_long": case("fault26_power24_down_long", fault(26, 50),
                                        pulse(24, -80., 10.3, 20.), end_s=60.),
    })
    return cases


def matrix_path(spec: ScenarioSpec, out: Path) -> Path:
    fault = next((event for event in spec.events if event.kind == "three_phase_ground_fault"), None)
    return bus_matrix_path(fault.target if fault else 31, out)


def bus_matrix_path(bus: int, out: Path) -> Path:
    if bus == 31:
        return OUT
    if bus == 16:
        return BUS16
    return out / "fault_matrices" / f"bus{bus}"


def run_case(name: str, spec: ScenarioSpec, out: Path, reuse: bool, reference_bus: int | None = None) -> str:
    target = out / name / "fixed"
    if all((target / file).is_file() for file in ("result.json", "scenario.json", "signals.npz")):
        if ScenarioSpec.read(target / "scenario.json").digest != spec.digest:
            raise ValueError(f"Existing scenario differs: {target}")
        return "cached"
    if reuse:
        source = PREVIOUS / name / "fixed"
        if ScenarioSpec.read(source / "scenario.json").digest != spec.digest:
            raise ValueError(f"Previous scenario differs: {source}")
        target.mkdir(parents=True, exist_ok=True)
        for file in ("scenario.json", "signals.npz", "result.json"):
            shutil.copy2(source / file, target / file)
        return "reused"
    matrices = bus_matrix_path(reference_bus, out.parent) if reference_bus is not None else matrix_path(spec, out)
    with patch.object(evaluation, "ElectricalBackend", lambda scenario: StudyBackend(scenario, None, matrices)):
        evaluation.evaluate(spec, FixedController(), target)
    return "simulated"


def main() -> None:
    cases = batch_cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--cases", nargs="+", choices=tuple(cases), default=list(cases))
    parser.add_argument("--reference-buses", nargs="+", type=int, choices=(16, *FAULT_BUSES))
    args = parser.parse_args()
    if args.reference_buses:
        selected = {f"normal_bus{bus}": (replace(cases["normal_long"], scenario_id=f"normal_bus{bus}"), bus)
                    for bus in args.reference_buses}
    else:
        selected = {name: (cases[name], None) for name in args.cases}
    paths = {bus_matrix_path(bus, args.out) if bus is not None else matrix_path(spec, args.out)
             for spec, bus in selected.values()}
    missing = sorted(path for path in paths if not (path / "manifest.json").is_file())
    if missing:
        parser.error("缺少矩阵清单 " + ", ".join(str(path) for path in missing))
    previous = scenarios()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case, name, spec, args.out / "references" if bus is not None else args.out,
                               name in previous, bus): name for name, (spec, bus) in selected.items()}
        failures = {}
        for future in as_completed(futures):
            name = futures[future]
            try:
                print(name, future.result(), flush=True)
            except Exception as error:
                failures[name] = str(error)
                print(name, error, flush=True)
        if failures:
            raise SystemExit(json.dumps(failures, ensure_ascii=False))


if __name__ == "__main__":
    main()
