"""Replay the final f4 MAPPO policy at 100 us and compare its 1 ms evaluation."""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import EnvConfig, VSGVectorEnv
from .mappo import MAPPOPolicy
from .plant import LinearPlant
from .train import settling_metrics


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results" / "marl" / "mappo_100k"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def replay(run_dir: Path, output: Path, h: float = .0001) -> dict:
    manifest_file = run_dir / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    if manifest.get("status") != "completed" or manifest.get("joint_steps") != 100000:
        raise RuntimeError("Final 100k training manifest is not completed")
    checkpoint_file = run_dir / "checkpoint.pt"
    trained_file = run_dir / "evaluation" / "trained_policy_f4.npz"
    trained_summary_file = run_dir / "evaluation" / "trained_policy.json"
    if not checkpoint_file.is_file() or not trained_file.is_file() or not trained_summary_file.is_file():
        raise FileNotFoundError("Final checkpoint or f4 evaluation artifacts are missing")
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    if checkpoint.get("joint_steps") != 100000:
        raise RuntimeError("Checkpoint does not contain the final 100k update")
    torch.set_num_threads(1)
    started = time.perf_counter()
    plant = LinearPlant(n_envs=1, fractions=[4], dt=.01, h=h,
                        method="harmonic_foh")
    env = VSGVectorEnv(plant, EnvConfig(decision_dt=.01, integration_dt=h))
    obs, state = env.reset()
    baseline_voltage = env.baseline["voltage"][0].copy()
    policy = MAPPOPolicy(checkpoint["obs_dim"], checkpoint["state_dim"])
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    warmup_wall = time.perf_counter()-started
    records: list[dict] = []
    termination = "time_limit"
    invalid = False
    rollout_start = time.perf_counter()
    for _ in range(env.horizon):
        with torch.no_grad():
            action = policy.act(torch.from_numpy(obs),
                                torch.from_numpy(state), True)[0].numpy()
        obs, state, reward, terminated, truncated, info = env.step(action)
        records.append({"time": float(env.state["time"][0]),
                        "frequency": env.state["frequency"][0].copy(),
                        "theta": env.state["theta"][0].copy(),
                        "power": env.state["power"][0].copy(),
                        "voltage": env.state["voltage"][0].copy(),
                        "M": env.M[0].copy(), "D": env.D[0].copy(),
                        "raw_reward": float(info["raw_reward"][0]),
                        "reward": float(reward[0])})
        if info["invalid_transition"][0]:
            invalid = True
        if terminated[0] or truncated[0]:
            if info["episodes"]:
                termination = info["episodes"][0]["reason"]
            break
    rollout_wall = time.perf_counter()-rollout_start
    arrays = {name: np.asarray([row[name] for row in records])
              for name in records[0]}
    output.mkdir(parents=True, exist_ok=True)
    trace_file = output / "replay_100us_f4.npz"
    np.savez_compressed(trace_file, **arrays)

    with np.load(trained_file, allow_pickle=False) as original:
        reference = {name: original[name].copy() for name in
                     ("time", "frequency", "theta", "power", "voltage", "M", "D")}
    previous = json.loads(trained_summary_file.read_text())
    previous_f4 = next(case for case in previous["scenarios"] if case["fraction"] == 4)
    # Both trajectories use the same 10 ms decision clock. Keep only points
    # observed in both when termination happens at different steps.
    time_to_index = {round(float(t), 8): index for index, t in enumerate(reference["time"])}
    pairs = [(index, time_to_index[round(float(t), 8)])
             for index, t in enumerate(arrays["time"])
             if round(float(t), 8) in time_to_index]
    if not pairs:
        raise ValueError("No coincident replay and training evaluation samples")
    a = np.asarray([pair[0] for pair in pairs]); b = np.asarray([pair[1] for pair in pairs])
    freq_abs = np.abs(arrays["frequency"][a]-reference["frequency"][b])
    voltage_abs = np.abs(arrays["voltage"][a]-reference["voltage"][b])
    result = {
        "status": "completed", "scenario_fraction": 4,
        "policy_mode": "deterministic", "method": "harmonic_foh",
        "replay_h_s": h,
        "training_evaluation_h_s": manifest["args"]["integration_dt"],
        "decision_dt_s": .01, "steps": len(records),
        "matched_samples": len(pairs),
        "termination_100us": termination,
        "termination_training_evaluation": previous_f4["termination"],
        "physical_end_s_100us": float(arrays["time"][-1]),
        "physical_end_s_training_evaluation": float(reference["time"][-1]),
        "invalid_transition": invalid,
        "max_frequency_difference_hz": float(freq_abs.max()),
        "max_voltage_difference_v": float(voltage_abs.max()),
        "max_voltage_relative_difference": float(np.max(
            voltage_abs/np.maximum(np.abs(reference["voltage"][b]), 1.))),
        "max_power_difference_w": float(np.max(np.abs(
            arrays["power"][a]-reference["power"][b]))),
        "max_M_difference": float(np.max(np.abs(arrays["M"][a]-reference["M"][b]))),
        "max_D_difference": float(np.max(np.abs(arrays["D"][a]-reference["D"][b]))),
        "baseline_voltage_v": baseline_voltage.tolist(),
        "warmup_wall_s": warmup_wall, "rollout_wall_s": rollout_wall,
        "joint_steps_per_s_excluding_warmup": len(records)/rollout_wall,
        "checkpoint_sha256": digest(checkpoint_file),
        "training_manifest_sha256": digest(manifest_file),
        "training_evaluation_sha256": digest(trained_file),
        "plant_py_sha256": digest(Path(__file__).with_name("plant.py")),
        "env_py_sha256": digest(Path(__file__).with_name("env.py")),
        "mappo_py_sha256": digest(Path(__file__).with_name("mappo.py")),
        "marl_linear_manifest_sha256": digest(ROOT/"build"/"marl_linear"/"manifest.json"),
        "trace_sha256": digest(trace_file),
        "settling_100us": settling_metrics(arrays, .01, baseline_voltage,
                                             termination == "time_limit"),
        "settling_training_evaluation": {
            "new_equilibrium_observed": previous_f4.get("new_equilibrium_observed"),
            "settling_time_s": previous_f4.get("settling_time_s"),
            "last_window": previous_f4.get("last_window")},
    }
    atomic_json(output/"replay_100us_f4.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--h", type=float, default=.0001)
    args = parser.parse_args()
    output = args.output or args.run_dir/"replay_100us_f4"
    print(json.dumps(replay(args.run_dir, output, args.h), indent=2), flush=True)


if __name__ == "__main__":
    main()
