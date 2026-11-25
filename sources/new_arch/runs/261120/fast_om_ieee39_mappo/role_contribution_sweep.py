"""对 IEEE39 候选窗口逐台实施配对 M/D 干预。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from role_scene_batch import ROOT as BASE, batch_cases, matrix_path
from role_scene_sweep import Intervention, StudyBackend, evaluation
from vsg_bench.controllers import FixedController
from vsg_bench.specs import ScenarioSpec

ROOT = BASE.parent / "role_contribution_v1"
BLOCKS = (
    ("fault14_power30_down_delayed", 10.7),
    ("fault14_power30_down_delayed", 11.0),
    ("fault8_power32_down_delayed", 11.9),
    ("fault26_250", 10.6),
)
FACTORS = (.5, 2.)
PARAMETERS = ("m", "d")
DURATION = .5
HORIZON = 4.


def block_name(case: str, start: float) -> str:
    return f"{case}_{start:.1f}s"


def run_path(out: Path, case: str, start: float, slot: int, parameter: str, factor: float) -> Path:
    return out / block_name(case, start) / f"vsg{slot+1:02d}_{parameter}_{factor:g}"


def paired_run(out: Path, case: str, spec: ScenarioSpec, pulse: Intervention) -> str:
    target = run_path(out, case, pulse.start_s, pulse.slot, pulse.parameter, pulse.factor)
    if not (target / "result.json").is_file():
        matrices = matrix_path(spec, BASE)
        with patch.object(evaluation, "ElectricalBackend", lambda s: StudyBackend(s, pulse, matrices)):
            evaluation.evaluate(spec, FixedController(), target)
    return f"{target.parent.name}/{target.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    cases = batch_cases()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = []
        for case, start in BLOCKS:
            spec = replace(cases[case], task=replace(cases[case].task, end_s=start + HORIZON))
            for slot in range(10):
                for parameter in PARAMETERS:
                    for factor in FACTORS:
                        pulse = Intervention(slot, start, start + DURATION, factor, parameter)
                        tasks.append(pool.submit(paired_run, args.out, case, spec, pulse))
        for task in as_completed(tasks):
            print(task.result(), flush=True)


if __name__ == "__main__":
    main()
