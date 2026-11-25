"""Measure existing original39 10 us exports with requested CPU workers."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from vsg_bench.envpool_backend import pool_types
from vsg_bench.envpool_build import native_sources


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def topology(cpus):
    result = []
    for cpu in cpus:
        folder = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        result.append(dict(cpu=cpu, package=int((folder / "physical_package_id").read_text()),
                           core=int((folder / "core_id").read_text())))
    return result


def measure(workers, phase, Spec, Pool, directory, source_manifest):
    cpus = list(range(workers))
    if not set(cpus) <= INITIAL_AFFINITY:
        raise RuntimeError("Contiguous requested CPUs are unavailable")
    os.sched_setaffinity(0, cpus)
    model = HERE / f"original39_{phase}_0.00001000.bin"
    previous = json.loads((HERE / "original39_10us_results.json").read_text())
    record = next(r for r in previous["records"]
                  if r["phase"] == phase and r["integration_s"] == 1e-5)
    if sha(model) != record["model_sha256"]:
        raise RuntimeError("Previously measured model changed")
    baseline = np.stack([source_manifest["baseline_M"], source_manifest["baseline_D"]], axis=-1)
    action = np.broadcast_to(baseline, (workers, 10, 2)).copy()
    started = time.perf_counter()
    pool = Pool(Spec(Spec.gen_config(
        model_file=str(model), num_envs=workers, num_threads=workers, batch_size=workers,
        thread_affinity_offset=0, h=1e-5, dt=.01,
        fault_on=.05 if phase == "fault" else 10., duration=.05 if phase == "fault" else 0.,
    )))
    setup_s = time.perf_counter() - started
    wall_times, cpu_times, accuracy = [], [], {}
    try:
        for repeat in range(4):
            pool.reset()
            begin, cpu_begin = time.perf_counter(), time.process_time()
            for tick in range(20):
                _, _, term, trunc, info = pool.step(action)
                if np.any(info["solver_error"]) or np.any(term | trunc):
                    raise RuntimeError("Electrical transition failed")
                for key in ("frequency", "theta", "power", "voltage", "x"):
                    if not np.isfinite(info[key]).all():
                        raise RuntimeError("Nonfinite electrical output")
                if not np.allclose(info["time"], (tick + 1) * .01, rtol=0, atol=1e-9):
                    raise RuntimeError("Wrong physical endpoint")
            wall_s = time.perf_counter() - begin
            cpu_s = time.process_time() - cpu_begin
            if repeat:
                wall_times.append(wall_s)
                cpu_times.append(cpu_s)
            print(json.dumps(dict(workers=workers, phase=phase, repeat=repeat,
                                  wall_s=wall_s, process_cpu_s=cpu_s,
                                  effective_cpu_count=cpu_s / wall_s)), flush=True)
        # Every slot must reproduce the previous single-environment endpoint.
        for key, limit in (("frequency", 1e-8), ("theta", 1e-8), ("power", .5),
                           ("voltage", .002), ("actual_open", 1e-9)):
            with np.load(HERE / f"trace_{phase}_{key}.npz") as ref:
                expected = ref["h10us"][-1, 0]
            error = float(np.max(np.abs(info[key] - expected)))
            accuracy[key] = error
            if error > limit:
                raise RuntimeError(f"Parallel endpoint differs: {key}: {error}")
    finally:
        pool.close()
    median = statistics.median(wall_times)
    total_simulated_ms = workers * 200
    total_advances = workers * 20
    result = dict(workers=workers, num_envs=workers, phase=phase,
                  cpu_topology=topology(cpus), physical_cores=len({(r["package"], r["core"]) for r in topology(cpus)}),
                  integration_s=1e-5, decision_s=.01, physical_s_per_environment=.2,
                  total_simulated_ms=total_simulated_ms, total_10ms_advances=total_advances,
                  wall_s=wall_times, process_cpu_s=cpu_times, median_wall_s=median,
                  median_effective_cpu_count=statistics.median(c / w for c, w in zip(cpu_times, wall_times)),
                  simulated_ms_per_wall_s=total_simulated_ms / median,
                  aggregate_wall_ms_per_10ms=median * 1000 / total_advances,
                  allocated_cpu_ms_per_10ms=workers * median * 1000 / total_advances,
                  cpu_time_ms_per_10ms=statistics.median(cpu_times) * 1000 / total_advances,
                  endpoint_maximum_absolute_difference_from_single_core=accuracy,
                  setup_s=setup_s, model_sha256=sha(model))
    (directory / f"{workers}workers_{phase}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 8, 50])
    args = parser.parse_args()
    if any(w < 1 for w in args.workers) or len(set(args.workers)) != len(args.workers):
        parser.error("Worker counts must be positive and unique")
    args.output.mkdir(parents=True, exist_ok=False)
    build_dir = ROOT / "outputs/vsg_bench/envpool_build"
    manifest = json.loads((build_dir / "build_manifest.json").read_text())
    extension = build_dir / manifest["extension_file"]
    if manifest["source_sha256"] != native_sources() or sha(extension) != manifest["extension_sha256"]:
        raise RuntimeError("Native source or extension provenance differs")
    Spec, _, Pool = pool_types(extension)
    source_manifest = json.loads((ROOT / "openmodelica_vsg/build/marl_fault/manifest.json").read_text())
    rows = []
    for workers in args.workers:
        for phase in ("steady", "fault"):
            rows.append(measure(workers, phase, Spec, Pool, args.output, source_manifest))
    result = dict(
        created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        scope="original39_physics_only_10us_not_Cordova_not_RL_training",
        timing="one warmup, three repeats, median; reset/setup excluded; full outputs and finite checks included",
        parallelism="one complete grid per environment, workers concurrent independent grids",
        cpu_model=subprocess.check_output(["lscpu"], text=True),
        cpu_quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
        extension_sha256=sha(extension), native_source_sha256=manifest["source_sha256"],
        script_sha256=sha(__file__), records=rows,
    )
    (args.output / "results.json").write_text(json.dumps(result, indent=2))


INITIAL_AFFINITY = os.sched_getaffinity(0)
if __name__ == "__main__":
    main()
