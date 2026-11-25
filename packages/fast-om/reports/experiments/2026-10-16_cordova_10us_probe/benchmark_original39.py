"""Single-core 10 us feasibility probe; this is not the Cordova model."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
cpu = min(os.sched_getaffinity(0))
os.sched_setaffinity(0, {cpu})

import numpy as np
from vsg_bench.envpool39 import export, refine_networks
from vsg_bench.envpool_backend import pool_types
from vsg_bench.envpool_build import native_sources
from vsg_bench.operating39 import PeriodicFaultPlant39
from vsg_bench.specs import EventSpec, ScenarioSpec, TaskSpec


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    build_dir = ROOT / "outputs/vsg_bench/envpool_build"
    manifest = json.loads((build_dir / "build_manifest.json").read_text())
    extension = build_dir / manifest["extension_file"]
    assert manifest["source_sha256"] == native_sources()
    assert manifest["extension_sha256"] == digest(extension)
    Spec, _, Pool = pool_types(extension)
    records, traces = [], {}
    for phase in ("steady", "fault"):
        events = () if phase == "steady" else (
            EventSpec("fault", "three_phase_ground_fault", 31, .05, .10),
        )
        for h in (1e-5, 5e-6):
            # Isolated export permits a probe finer than the production whitelist.
            # The production validation registry and its qualified cases stay intact.
            scenario = ScenarioSpec(
                "probe_" + phase, "GRID39-A10", events,
                TaskSpec(end_s=.20, confirmation_s=.02), integration_s=h,
                initialization="periodic_original39",
            )
            prepare_start = time.perf_counter()
            plant = PeriodicFaultPlant39(1, h=.0001, dt=.01,
                                         fault_on=.05 if events else 10.)
            refine_networks(plant, h)
            plant.stage_networks = []
            model = HERE / f"original39_{phase}_{h:.8f}.bin"
            export(plant, scenario, model)
            prepare_s = time.perf_counter() - prepare_start
            pool = Pool(Spec(Spec.gen_config(
                model_file=str(model), num_envs=1, num_threads=1,
                batch_size=1, h=h, dt=.01, fault_on=.05 if events else 10.,
                duration=.05 if events else 0.,
            )))
            action = np.stack([plant.baseline_M, plant.baseline_D], axis=-1)[None]
            durations, cpu_durations, trace = [], [], []
            try:
                for repeat in range(4):
                    pool.reset()
                    current = []
                    begin, cpu_begin = time.perf_counter(), time.process_time()
                    for _ in range(20):
                        _, _, terminated, truncated, info = pool.step(action)
                        if (np.any(info["solver_error"]) or
                                np.any(terminated | truncated)):
                            raise RuntimeError("Electrical simulation failed")
                        for key in ("frequency", "theta", "power", "voltage", "x"):
                            if not np.isfinite(info[key]).all():
                                raise RuntimeError("Nonfinite " + key)
                        current.append({key: np.array(info[key], copy=True) for key in
                                        ("time", "frequency", "theta", "power", "voltage", "actual_open")})
                    elapsed = time.perf_counter() - begin
                    cpu_elapsed = time.process_time() - cpu_begin
                    if repeat:
                        durations.append(elapsed)
                        cpu_durations.append(cpu_elapsed)
                    trace = current
            finally:
                pool.close()
            traces[phase, h] = trace
            median = statistics.median(durations)
            row = dict(phase=phase, integration_s=h, decision_s=.01,
                       simulated_s=.20, internal_steps=round(.20 / h),
                       num_envs=1, num_threads=1, cpu_affinity=[cpu],
                       wall_s=durations, cpu_s=cpu_durations, median_wall_s=median,
                       simulated_ms_per_wall_s=200 / median,
                       mean_wall_ms_per_10ms=median * 1000 / 20,
                       preparation_s=prepare_s, model_sha256=digest(model),
                       initialization=plant.periodic_point.metadata())
            records.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "initialization"}), flush=True)
    comparisons = []
    for phase in ("steady", "fault"):
        coarse, fine = traces[phase, 1e-5], traces[phase, 5e-6]
        errors = {}
        for key in ("time", "frequency", "theta", "power", "voltage", "actual_open"):
            a = np.stack([v[key] for v in coarse])
            b = np.stack([v[key] for v in fine])
            errors[key] = float(np.max(np.abs(a - b)))
            np.savez_compressed(HERE / f"trace_{phase}_{key}.npz", h10us=a, h5us=b)
        comparisons.append(dict(phase=phase, maximum_absolute_differences=errors))
    result = dict(
        scope="original39_feasibility_only_not_Cordova_not_training_not_independent_solver_validation",
        timing="one warmup plus three repeats; reset/export excluded; full native state return and finite checks included",
        step_method="dense harmonic FOH electrical transitions with VSG predictor-corrector",
        contact_clock_s=.0001, extension_sha256=digest(extension),
        native_source_sha256=manifest["source_sha256"], records=records,
        step_refinement=comparisons,
    )
    (HERE / "original39_10us_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(comparisons), flush=True)


if __name__ == "__main__":
    run()
