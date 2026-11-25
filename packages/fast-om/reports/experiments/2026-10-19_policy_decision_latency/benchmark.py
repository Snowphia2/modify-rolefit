"""Measure one-grid deterministic decisions using the existing CPU runtime.

Run from the repository root with .venv-marl/bin/python. Timings include
NumPy/Torch views and returning NumPy actions, exclude observation construction,
physical simulation, model loading, and warmup. No environment batching is used.
"""
from __future__ import annotations

import os

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path[:0] = [
    str(ROOT / "envpool_openmodelica_lab/vendor/envpool"),
    str(ROOT / "envpool_openmodelica_lab/native"),
]
from adapter import NativeVectorEnv
from openmodelica_vsg.marl.mappo import MAPPOPolicy as Policy39
from envpool_openmodelica_lab.training118.mappo import MAPPOPolicy as Policy118

OUT = Path(__file__).resolve().parent
CASES = [
    ("ieee39", Policy39, "VSG39Fault-v0", 0.94,
     "openmodelica_vsg/results/marl_fault/envpool_curriculum_0p0_0p6_1M_seed7/stage8_0.90_1.00/best.pt"),
    ("ieee118", Policy118, "VSG118Fault-v0", 2.78,
     "envpool_openmodelica_lab/results/training118/curriculum_reset_0p0_0p8_1M_seed7/stage20_2.70_2.80/checkpoint.pt"),
]


def collect(policy, task, duration, saved, name):
    env = NativeVectorEnv(task, 1, num_threads=1, h=0.001, dt=0.01,
                          horizon_s=30.0, survival_only=saved["environment"]["survival_only"],
                          gamma=0.9995)
    observations, states, times = [], [], []
    try:
        obs, state = env.reset(durations=[duration])
        for step in range(3000):
            # A set of real inputs spanning prefault, fault, and recovery.
            if step % 40 == 0:
                observations.append(obs.copy())
                states.append(state.copy())
                times.append(step * 0.01)
            actions = policy.act(torch.from_numpy(obs), torch.from_numpy(state), True)[0].numpy()
            obs, state, _, term, trunc, info = env.step(actions)
            if info["invalid_transition"].any():
                raise RuntimeError("Invalid observation collection trajectory")
            if (term | trunc).any():
                outcome = info["episodes"]
                break
        else:
            raise RuntimeError("Trajectory did not terminate at the horizon")
    finally:
        env.close()
    np.savez_compressed(OUT / f"{name}_inputs.npz", observations=observations,
                        states=states, time_s=times)
    print(json.dumps({"collected": name, "inputs": len(times), "outcome": outcome}), flush=True)
    return list(zip(observations, states)), outcome


def measure(fn, inputs, warmup=300, repeats=3, iterations=2000):
    for i in range(warmup):
        fn(*inputs[i % len(inputs)])
    rounds = []
    for repeat in range(repeats):
        samples = np.empty(iterations)
        for i in range(iterations):
            obs, state = inputs[(repeat * iterations + i) % len(inputs)]
            start = time.perf_counter_ns()
            actions = fn(obs, state)
            samples[i] = (time.perf_counter_ns() - start) / 1e6
        if not np.isfinite(actions).all():
            raise RuntimeError("Nonfinite decision")
        rounds.append(samples)
    values = np.concatenate(rounds)
    return dict(mean_ms=float(values.mean()), p50_ms=float(np.median(values)),
                p95_ms=float(np.percentile(values, 95)), p99_ms=float(np.percentile(values, 99)),
                min_ms=float(values.min()), max_ms=float(values.max()),
                round_mean_ms=[float(x.mean()) for x in rounds],
                warmup=warmup, repeats=repeats, iterations_per_repeat=iterations,
                samples_ms=values.tolist())


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(7)
    result = dict(created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  python=sys.executable, torch=torch.__version__, numpy=np.__version__,
                  platform=platform.platform(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                  device="cpu", dtype="float32", batch_environments=1,
                  control_period_ms=10, interop_threads=1,
                  measurement="prepared NumPy observation/state to NumPy deterministic actions",
                  excluded=["model loading", "warmup", "observation construction", "M/D mapping", "physical simulation"],
                  cases=[])
    for name, cls, task, duration, relative in CASES:
        path = ROOT / relative
        saved = torch.load(path, map_location="cpu", weights_only=False)
        policy = cls(saved["obs_dim"], saved["state_dim"], saved.get("n_agents", 10))
        policy.load_state_dict(saved["policy"])
        policy.eval()
        torch.set_num_threads(1)
        inputs, outcome = collect(policy, task, duration, saved, name)

        def existing(obs, state):
            return policy.act(torch.from_numpy(obs), torch.from_numpy(state), True)[0].numpy()

        @torch.no_grad()
        def actor_only(obs, state):
            return policy.actor(torch.from_numpy(obs)).tanh().numpy()

        # This action-only path retains the checkpoint's deterministic output.
        max_difference = max(float(np.max(np.abs(existing(o, s) - actor_only(o, s)))) for o, s in inputs)
        if max_difference != 0:
            raise AssertionError(f"Different deterministic actions: {max_difference}")
        row = dict(name=name, checkpoint=str(path),
                   checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   n_agents=policy.n_agents, obs_dim=policy.obs_dim, state_dim=policy.state_dim,
                   actor_parameters=sum(p.numel() for p in policy.actor.parameters()),
                   observation_dtype=str(inputs[0][0].dtype),
                   action_shape=list(existing(*inputs[0]).shape), input_samples=len(inputs),
                   trajectory_outcome=outcome, actor_max_abs_difference=max_difference, timings=[])
        for threads in (1, 4):
            torch.set_num_threads(threads)
            for label, fn in (("existing_act", existing), ("actor_only", actor_only)):
                stats = measure(fn, inputs)
                row["timings"].append(dict(threads=threads, path=label, **stats))
                print(json.dumps(dict(name=name, threads=threads, path=label,
                                      **{k: v for k, v in stats.items() if k != "samples_ms"})), flush=True)
        result["cases"].append(row)
        (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
