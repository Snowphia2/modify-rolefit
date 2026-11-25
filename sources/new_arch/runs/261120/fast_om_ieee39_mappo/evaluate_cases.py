"""在同一 IEEE39 上冻结比较三套 MAPPO 和固定 M/D。"""

from __future__ import annotations

import argparse
import importlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from openmodelica_vsg.marl.fault_plant import FaultPlant
from vsg_bench.backends import ElectricalBackend
from vsg_bench.controllers import FixedController
from vsg_bench.envpool39 import source_slots
from vsg_bench.specs import EventSpec, ScenarioSpec

from config import OUTPUT_ROOT, REWARD_METHODS, SCENARIO_PATH

evaluate_module = importlib.import_module("vsg_bench.evaluate")

BASE_CASES = ("normal", "bus31_50ms", "bus31_120ms", "source35_up", "source35_down")
ALTERNATE_FAULT = "bus16_50ms"
FIXED_FACTORS = {"fixed": 1.0, "fixed_max": 4.0}


class SourcePowerPlant(FaultPlant):
    """沿用原版零状态初始化，在给定时刻对一个 VSG 的有功设定做脉冲。"""

    def __init__(self, spec: ScenarioSpec, event: EventSpec) -> None:
        super().__init__(1, h=spec.integration_s, dt=spec.decision_s)
        self.event = event
        self.source_index = source_slots()[event.target]
        self.initial_pset = self.pset_w[self.source_index]
        self.active = False
        self.actual_log: list[dict] = []

    def _events(self) -> None:
        super()._events()
        now = float(self.time[0])
        active = now >= self.event.on_s - 1e-9 and (
            self.event.off_s is None or now < self.event.off_s - 1e-9
        )
        if active != self.active:
            self.active = active
            self.pset_w[self.source_index] = self.initial_pset + active * self.event.amplitude * 1e6
            self.actual_log.append({"event_id": self.event.event_id, "target": self.event.target,
                                    "amplitude_mw": self.event.amplitude,
                                    "time_s": now, "active": active})


class EvaluationBackend(ElectricalBackend):
    """为指定扰动复用原电气后端接口及控制器观测。"""

    def __init__(self, spec: ScenarioSpec, *, bus16_matrices: Path) -> None:
        event = spec.events[0]
        super().__init__(replace(spec, events=()))
        self.scenario = spec
        if event.kind == "source_power":
            self.plant = SourcePowerPlant(spec, event)
        else:
            manifest = json.loads((bus16_matrices / "manifest.json").read_text())
            if manifest["fault_bus"] != event.target or event.off_s is None:
                raise ValueError("故障矩阵位置或切除时刻不匹配")
            self.plant = FaultPlant(1, h=spec.integration_s, dt=spec.decision_s,
                                    matrices_dir=bus16_matrices, fault_on=event.on_s)
            output_names = next(iter(self.plant.networks.values())).output_names
            self.plant.fault_node_output[:] = [
                output_names.index(f"nodeVoltage[{node + 1}]")
                for node in manifest["fault_node_indices"]
            ]
            self.duration = event.off_s - event.on_s


def scenarios() -> dict[str, ScenarioSpec]:
    trained = ScenarioSpec.read(SCENARIO_PATH)
    fault = trained.events[0]
    definitions = {
        "normal": (),
        "bus31_50ms": trained.events,
        "bus31_120ms": (replace(fault, off_s=10.12),),
        "bus16_50ms": (replace(fault, event_id="bus16_fault", target=16),),
        "source35_up": (EventSpec("source35_up", "source_power", 35, 10.0, 12.0, amplitude=80.0),),
        "source35_down": (EventSpec("source35_down", "source_power", 35, 10.0, 12.0, amplitude=-80.0),),
    }
    return {
        case: trained if case == "bus31_50ms" else replace(
            trained, scenario_id=f"ieee39_eval_{case}", events=events, provenance="work2_frozen_eval_v1"
        )
        for case, events in definitions.items()
    }


def evaluate_one(case: str, method: str, checkpoint: Path | None, output: Path) -> tuple[str, str]:
    spec = scenarios()[case]
    out = output / case / method
    factor = FIXED_FACTORS.get(method, 1.0)
    controller = FixedController(m_factor=factor, d_factor=factor)

    def build_backend(scenario: ScenarioSpec) -> EvaluationBackend:
        return EvaluationBackend(scenario, bus16_matrices=output / "bus16_matrices")

    if case == ALTERNATE_FAULT or case.startswith("source35_"):
        with patch.object(evaluate_module, "ElectricalBackend", build_backend):
            evaluate_module.evaluate(spec, controller, out, checkpoint=checkpoint)
    else:
        evaluate_module.evaluate(spec, controller, out, checkpoint=checkpoint)
    return case, method


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", choices=tuple(scenarios()), nargs="+", default=list(BASE_CASES))
    methods = (*FIXED_FACTORS, *REWARD_METHODS)
    parser.add_argument("--methods", choices=methods, nargs="+", default=list(methods))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    paths: dict[str, Path | None] = dict.fromkeys(args.methods)
    for method in set(args.methods).intersection(REWARD_METHODS):
        completed = sorted(
            f.parent / "checkpoint.pt" for f in (OUTPUT_ROOT / method).glob("*/training_report.json")
            if (f.parent / "checkpoint.pt").is_file()
        )
        if len(completed) != 1:
            raise ValueError(f"{method}: 当前实验预期有唯一已完成的训练，找到 {len(completed)} 组")
        paths[method] = completed[0]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(evaluate_one, case, method, ckpt, args.output): (case, method)
            for case in args.cases for method, ckpt in paths.items()
        }
        errors = []
        for future in as_completed(futures):
            case, method = futures[future]
            try:
                future.result()
            except Exception as exc:
                errors.append(f"{case}/{method}: {exc}")
                print(errors[-1], flush=True)
            else:
                print(f"完成 {case}/{method}", flush=True)
    if errors:
        raise RuntimeError("\n".join(errors))


if __name__ == "__main__":
    main()
