"""Compare the full-state linear EMT backend with frozen OpenModelica runs.

The three fixed M=.02, D=.2 load-step scenarios share a 20 s pre-event
snapshot.  Native CSV samples are selected at the exact same physical times.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .plant import LinearPlant


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "results" / "load_sweep_v1" / "refinement"
OUTPUT = ROOT / "results" / "marl" / "validation"
MACHINE_IDS = ("2772", "2336", "2376", "2457", "2417", "2537", "2497", "2164", "2577", "2256")
GATES = {"frequency_hz": .005, "bus8_relative": .01,
         "phase_deg": 5., "slip_time_s": .1}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def native_data(fraction: int, times: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    folder = NATIVE / f"f{fraction}"
    metadata = json.loads((folder / "metadata.json").read_text())
    path = folder / "signals.csv"
    if metadata["status"] != "completed" or metadata["fraction"] != fraction:
        raise ValueError(f"Invalid native run metadata for f{fraction}")
    actual_hash = sha256(path)
    if actual_hash != metadata["raw_csv_sha256"]:
        raise ValueError(f"Native CSV hash mismatch for f{fraction}")
    requested = {round(float(t), 9): i for i, t in enumerate(times)}
    keys = ["time"]
    keys += [f"control_{sid}.omega" for sid in MACHINE_IDS]
    keys += [f"control_{sid}.theta" for sid in MACHINE_IDS]
    keys += [f"measuredP_{sid}" for sid in MACHINE_IDS]
    keys += [f"bus08_vll_{phase}_V" for phase in ("ab", "bc", "ca")]
    keys += ["originalLoadP_W", "stepP_W"]
    values = np.full((len(times), len(keys)), np.nan, dtype=np.float64)
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        indices = [header.index(key) for key in keys]
        for row in reader:
            position = requested.get(round(float(row[0]), 9))
            if position is not None:
                # The last duplicate at an event time is the right-continuous value.
                values[position] = [float(row[index]) for index in indices]
    if not np.isfinite(values).all() or not np.allclose(values[:, 0], times, atol=1e-8):
        raise ValueError(f"Missing, nonfinite or off-grid native samples for f{fraction}")
    bus_line = values[:, 31:34]
    # Balanced instantaneous three-phase line-to-line RMS proxy.
    bus8 = np.sqrt(np.sum(bus_line**2, axis=1) / 3.)
    return {"frequency": values[:, 1:11] / (2*math.pi),
            "theta": values[:, 11:21], "power": values[:, 21:31],
            "bus8": bus8, "loadP": values[:, 34], "stepP": values[:, 35]}, metadata


def slip_time(theta: np.ndarray, times: np.ndarray) -> float | None:
    relative = theta - theta[:, :1]
    excursion = relative - relative[:1]
    hits = np.flatnonzero(np.max(np.abs(excursion), axis=1) >= 2*math.pi)
    return float(times[hits[0]]) if len(hits) else None


def compare(approx: dict[str, np.ndarray], reference: dict[str, np.ndarray],
            times: np.ndarray) -> dict:
    phase = (approx["theta"] - approx["theta"][:, :1]) - \
            (reference["theta"] - reference["theta"][:, :1])
    phase_deg = np.max(np.abs(phase)) * 180 / math.pi
    frequency = np.max(np.abs(approx["frequency"] - reference["frequency"]))
    bus = np.max(np.abs(approx["bus8"] - reference["bus8"]) /
                 np.maximum(np.abs(reference["bus8"]), 1.))
    slip_a = slip_time(approx["theta"], times)
    slip_r = slip_time(reference["theta"], times)
    slip_delta = abs(slip_a-slip_r) if slip_a is not None and slip_r is not None \
        else (0. if slip_a is None and slip_r is None else None)
    gate = (frequency < GATES["frequency_hz"] and bus < GATES["bus8_relative"]
            and phase_deg < GATES["phase_deg"] and slip_delta is not None
            and slip_delta < GATES["slip_time_s"])
    return {"max_frequency_abs_hz": float(frequency),
            "max_relative_phase_error_deg": float(phase_deg),
            "max_bus8_relative_error": float(bus),
            "max_power_abs_w": float(np.max(np.abs(approx["power"]-reference["power"]))),
            "slip_time_approx_s": slip_a, "slip_time_reference_s": slip_r,
            "slip_time_abs_error_s": slip_delta, "gate_pass": bool(gate)}


def run(h: float, output: Path, horizon_s: float = 20., dt: float = .01,
        method: str = "harmonic_foh") -> dict:
    if horizon_s <= 0 or dt <= 0 or h <= 0 or not math.isclose(round(dt/h)*h, dt, abs_tol=1e-12):
        raise ValueError("Positive horizon, dt and h are required, with dt divisible by h")
    if not math.isclose(round(horizon_s/dt)*dt, horizon_s, abs_tol=1e-12):
        raise ValueError("horizon must be divisible by dt")
    output.mkdir(parents=True, exist_ok=True)
    label = f"h{round(h*1e6)}us"
    started = time.perf_counter()
    plant = LinearPlant(n_envs=3, fractions=[3, 4, 5], dt=dt, h=h,
                        method=method)
    warmup_wall = time.perf_counter() - started
    count = round(horizon_s / dt)
    times = 20. + np.arange(count+1, dtype=np.float64)*dt
    observed = plant.observe()
    trace = {key: np.empty((count+1, *observed[key].shape), dtype=float)
             for key in ("frequency", "theta", "power", "voltage")}
    for key in trace:
        trace[key][0] = observed[key]
    fixed_m = np.full((3, 10), .02)
    fixed_d = np.full((3, 10), .2)
    rollout_start = time.perf_counter()
    for index in range(1, count+1):
        state = plant.step(fixed_m, fixed_d)
        for key in trace:
            trace[key][index] = state[key]
        if index % max(1, round(1/dt)) == 0:
            print(f"{label}: {index*dt:.1f}/{horizon_s:g} s, elapsed {time.perf_counter()-rollout_start:.1f} s", flush=True)
    rollout_wall = time.perf_counter()-rollout_start
    if not all(np.isfinite(value).all() for value in trace.values()):
        raise FloatingPointError("Nonfinite trajectory")
    scenarios = []
    for slot, fraction in enumerate((3, 4, 5)):
        approx = {key: trace[key][:, slot] for key in ("frequency", "theta", "power")}
        approx["bus8"] = trace["voltage"][:, slot, 7]
        native, metadata = native_data(fraction, times)
        metrics = compare(approx, native, times)
        np.savez_compressed(output / f"{label}_f{fraction}.npz", time=times,
                            frequency=approx["frequency"], theta=approx["theta"],
                            power=approx["power"], voltage=trace["voltage"][:, slot],
                            native_frequency=native["frequency"], native_theta=native["theta"],
                            native_power=native["power"], native_bus8=native["bus8"],
                            native_loadP=native["loadP"], native_stepP=native["stepP"])
        scenarios.append({"fraction": fraction, "native_csv_sha256": metadata["raw_csv_sha256"],
                          "native_tolerance": metadata["tolerance"],
                          "native_max_step_s": metadata["max_step_s"], **metrics})
    summary = {"status": "completed", "method": method,
               "plant_py_sha256": sha256(Path(__file__).with_name("plant.py")),
               "manifest_sha256": sha256(plant.matrices_dir / "manifest.json"),
               "source_controls_mo_sha256": sha256(ROOT / "modelica" / "VSG39" / "Controls.mo"),
               "extracted_controls_sha256": sha256(ROOT / "data" / "extracted" / "controls.json"),
               "h_s": h, "decision_dt_s": dt,
               "horizon_s": horizon_s, "joint_steps": int(count*3),
               "warmup_wall_s": warmup_wall, "rollout_wall_s": rollout_wall,
               "joint_steps_per_s_excluding_warmup": count*3/rollout_wall,
               "joint_steps_per_s_including_warmup": count*3/(warmup_wall+rollout_wall),
               "gates": GATES, "scenarios": scenarios}
    (output / f"{label}.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def compare_existing(output: Path, h_values_us: tuple[int, ...] = (200, 500)) -> dict:
    """Measure coarser integration against the 100 us trajectory on one grid."""
    cases = []
    for coarse in h_values_us:
        for fraction in (3, 4, 5):
            with np.load(output / f"h100us_f{fraction}.npz") as fine_file, \
                    np.load(output / f"h{coarse}us_f{fraction}.npz") as coarse_file:
                times = fine_file["time"]
                if not np.array_equal(times, coarse_file["time"]):
                    raise ValueError("Integration comparisons require identical sample times")
                fine = {key: fine_file[key] for key in ("frequency", "theta", "power")}
                fine["bus8"] = fine_file["voltage"][:, 7]
                candidate = {key: coarse_file[key] for key in ("frequency", "theta", "power")}
                candidate["bus8"] = coarse_file["voltage"][:, 7]
                cases.append({"candidate_h_us": coarse, "reference_h_us": 100,
                              "fraction": fraction, **compare(candidate, fine, times)})
    result = {"status": "completed", "scope": "same backend integration-step sensitivity",
              "cases": cases}
    (output / "cross_step.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def dynamic_compare(output: Path, seed: int = 17, horizon_s: float = 1.,
                    dt: float = .01, coarse_h: float = .001) -> dict:
    """Compare deterministic smoothed dynamic M/D commands at two substeps.

    This is numerical step sensitivity against a 100 us reference, not an
    OpenModelica validation of time-varying M/D inputs.
    """
    if not math.isclose(round(horizon_s/dt)*dt, horizon_s, abs_tol=1e-12):
        raise ValueError("Dynamic horizon must divide by the decision interval")
    output.mkdir(parents=True, exist_ok=True)
    created = time.perf_counter()
    plants = {h: LinearPlant(n_envs=3, fractions=[3, 4, 5], dt=dt, h=h,
                             method="harmonic_foh") for h in (.0001, coarse_h)}
    startup_wall = time.perf_counter() - created
    count = round(horizon_s/dt)
    times = 20. + np.arange(count+1)*dt
    traces = {}
    for h, plant in plants.items():
        initial = plant.observe()
        traces[h] = {key: np.empty((count+1, *initial[key].shape))
                     for key in ("frequency", "theta", "power", "voltage")}
        for key in traces[h]:
            traces[h][key][0] = initial[key]
    rng = np.random.default_rng(seed)
    target = np.zeros((3, 10, 2))
    commands = np.zeros_like(target)
    all_m = np.empty((count, 3, 10))
    all_d = np.empty_like(all_m)
    started = time.perf_counter()
    timings = {h: 0. for h in plants}
    for index in range(1, count+1):
        step = index-1
        if step == 0:
            # Sustained opposing extremes reach the policy's M=.005 and D=.8
            # neighborhood after smoothing, across every scenario and machine.
            signs = np.where(np.arange(10) % 2 == 0, -1., 1.)
            target[:, :, 0] = signs[None, :]
            target[:, :, 1] = -signs[None, :]
        elif step == 40:
            target = rng.uniform(-1., 1., size=(3, 10, 2))
        elif 40 < step < 70 and step % 5 == 0:
            target = rng.uniform(-1., 1., size=(3, 10, 2))
        elif step == 70:
            target *= -1.
        commands += .2*(target-commands)
        inertia = .02 * np.power(4., commands[:, :, 0])
        damping = .2 * np.power(4., commands[:, :, 1])
        all_m[step], all_d[step] = inertia, damping
        for h, plant in plants.items():
            tick = time.perf_counter()
            state = plant.step(inertia, damping)
            timings[h] += time.perf_counter() - tick
            for key in traces[h]:
                traces[h][key][index] = state[key]
    if not all(np.isfinite(value).all() for trace in traces.values()
               for value in trace.values()):
        raise FloatingPointError("Nonfinite dynamic comparison trajectory")
    cases = []
    for slot, fraction in enumerate((3, 4, 5)):
        def view(h: float) -> dict[str, np.ndarray]:
            trace = traces[h]
            return {"frequency": trace["frequency"][:, slot],
                    "theta": trace["theta"][:, slot],
                    "power": trace["power"][:, slot],
                    "bus8": trace["voltage"][:, slot, 7]}
        metrics = compare(view(coarse_h), view(.0001), times)
        cases.append({"fraction": fraction, **metrics})
    file = output / f"dynamic_{round(coarse_h*1e6)}us_vs_100us.npz"
    np.savez_compressed(file, time=times, M=all_m, D=all_d,
                        fine_frequency=traces[.0001]["frequency"],
                        fine_theta=traces[.0001]["theta"],
                        fine_power=traces[.0001]["power"],
                        fine_voltage=traces[.0001]["voltage"],
                        coarse_frequency=traces[coarse_h]["frequency"],
                        coarse_theta=traces[coarse_h]["theta"],
                        coarse_power=traces[coarse_h]["power"],
                        coarse_voltage=traces[coarse_h]["voltage"])
    summary = {"status": "completed", "method": "harmonic_foh",
               "comparison_scope": "same backend dynamic-action step sensitivity; no native dynamic reference",
               "seed": seed, "horizon_s": horizon_s, "decision_dt_s": dt,
               "reference_h_s": .0001, "candidate_h_s": coarse_h,
               "joint_steps": count*3, "startup_wall_s": startup_wall,
               "rollout_wall_s": time.perf_counter()-started,
               "per_backend_step_wall_s": {f"h{round(h*1e6)}us": elapsed
                                           for h, elapsed in timings.items()},
               "M_min": float(all_m.min()), "M_max": float(all_m.max()),
               "D_min": float(all_d.min()), "D_max": float(all_d.max()),
               "plant_py_sha256": sha256(Path(__file__).with_name("plant.py")),
               "manifest_sha256": sha256(plants[.0001].matrices_dir / "manifest.json"),
               "source_controls_mo_sha256": sha256(ROOT / "modelica" / "VSG39" / "Controls.mo"),
               "extracted_controls_sha256": sha256(ROOT / "data" / "extracted" / "controls.json"),
               "cases": cases}
    (output / f"dynamic_{round(coarse_h*1e6)}us_vs_100us.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h", type=float, default=.0001)
    parser.add_argument("--horizon", type=float, default=20.)
    parser.add_argument("--dt", type=float, default=.01)
    parser.add_argument("--method", choices=("harmonic_foh", "foh", "tustin"),
                        default="harmonic_foh")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--compare-existing", action="store_true")
    parser.add_argument("--dynamic-compare", action="store_true")
    parser.add_argument("--dynamic-seed", type=int, default=17)
    args = parser.parse_args()
    if args.dynamic_compare:
        result = dynamic_compare(args.output, args.dynamic_seed, args.horizon,
                                 args.dt, args.h)
    elif args.compare_existing:
        result = compare_existing(args.output)
    else:
        result = run(args.h, args.output, args.horizon, args.dt, args.method)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
