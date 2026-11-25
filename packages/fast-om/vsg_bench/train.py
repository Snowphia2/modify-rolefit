"""Single-scenario CPU training entry for declared PPO/SAC adapted baselines.

This initial runner uses normalized existing M/D bounds, not unconverted paper
H/droop values. Replay and PPO updates keep their different reward semantics.
"""
from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict
import json
import random
from pathlib import Path
import time
from typing import cast

import numpy as np
import torch

from .algorithms.ppo import IndependentPPO, PPOConfig
from .algorithms.sac import IndependentSAC, SACConfig
from .controllers import RelativeActionAdapter
from .features import kang_observation, kang_reward, yang_reward
from .metrics import Trace, score, signals_unsafe
from .specs import ScenarioSpec
from .provenance import save_provenance
from .suite import Suite
from .sampling import ScenarioSampler, read_training_source, TrainingCurriculum
from .signals import control_signals, control_mask
from .ippo import FEATURES, local_observations, local_rewards

PPO_METHODS = frozenset({"kang_ppo_adapted", "ippo_local"})


def continuation_source_hashes() -> dict:
    root = Path(__file__).resolve().parent
    names = ("train.py", "algorithms/sac.py", "algorithms/ppo.py", "../openmodelica_vsg/marl/mappo.py", "features.py", "signals.py", "controllers.py",
             "sampling.py", "metrics.py", "checkpoint_state.py", "random_state.py", "ippo.py")
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def ring(n: int) -> np.ndarray:
    adjacency = np.zeros((n, n), dtype=bool)
    for i in range(n):
        adjacency[i, (i-1) % n] = adjacency[i, (i+1) % n] = True
    return adjacency


def observations(signals: dict, previous: dict | None, method: str, adjacency: np.ndarray,
                 command: np.ndarray, end_s: float, reference_hz: float = 60.,
                 voltage_base_v: float = 22000.) -> tuple[np.ndarray, np.ndarray]:
    signals = control_signals(signals)
    previous = control_signals(previous) if previous is not None else None
    if method == 'ippo_local':
        return local_observations(signals, previous, command, end_s, reference_hz, voltage_base_v)
    raw = kang_observation(signals, previous)
    live = signals.get("active_agents", np.ones_like(signals["frequency"], bool))
    observed = raw.copy()
    observed[..., 0] = np.where(live, raw[..., 0], 60.)
    observed[..., 1] = np.where(live, raw[..., 1], 0.)
    if method == 'kang_ppo_adapted':
        normalized = observed.copy()
        normalized[..., 0] = (observed[..., 0]-60)/2
        normalized[..., 1] /= 10
        normalized[..., 2] /= end_s
        normalized = np.where(live[..., None], normalized, 0.)
        return normalized.astype(np.float32), raw
    # Ideal fixed ring neighbors; delta frequency converted to angular units.
    parts = [(signals["power"]/1e9)[..., None], (observed[..., 0]-60)[..., None], observed[..., 1:2]]
    neighbors = np.stack([np.flatnonzero(row) for row in adjacency])
    parts.extend([(observed[:, neighbors, 0]-60), observed[:, neighbors, 1]])
    return np.where(live[..., None], np.concatenate(parts, axis=-1), 0.).astype(np.float32), raw


def train(spec: ScenarioSpec | Suite | TrainingCurriculum, method: str, steps: int, output: Path, seed: int | None = None,
          rollout_steps: int | None = None, batch: int | None = None, hidden: tuple[int, ...] | None = None,
          resume: Path | None = None, replay_capacity: int | None = None, preserve_rollout: bool = False,
          electrical_backend: str | None = None, envpool_threads: int | None = None,
          progress_interval: int = 0) -> dict:
    saved = None
    if resume is not None:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["metadata"]["method"] != method or "runner_state" not in saved or "learner_state" not in saved:
            raise ValueError("Checkpoint lacks complete runner/learner state")
        if (saved["runner_state"].get("version") != 2
                or saved["runner_state"].get("implementation_source_sha256") != continuation_source_hashes()):
            raise ValueError("Exact continuation checkpoint version or implementation sources differ")
        original = saved["metadata"]
        if ((seed is not None and seed != original["seed"])
                or (batch is not None and batch != original["algorithm"]["batch"])
                or (hidden is not None and tuple(hidden) != tuple(original["algorithm"]["hidden"]))
                or (replay_capacity is not None and replay_capacity != original["algorithm"].get("capacity"))
                or (rollout_steps is not None and rollout_steps != original.get("rollout_steps", 128))):
            raise ValueError("Continuation cannot override saved algorithm configuration")
        seed, batch = original["seed"], original["algorithm"]["batch"]
        hidden, replay_capacity = tuple(original["algorithm"]["hidden"]), original["algorithm"].get("capacity")
        rollout_steps = original.get("rollout_steps", 128)
    seed = 7 if seed is None else seed
    batch = 128 if batch is None else batch
    rollout_steps = 128 if rollout_steps is None else rollout_steps
    if steps < 1 or rollout_steps < 1 or batch < 1 or (replay_capacity is not None and replay_capacity < batch):
        raise ValueError("Budgets must be positive")
    if type(progress_interval) is not int or progress_interval < 0:
        raise ValueError('Progress interval must be a nonnegative integer')
    if method not in {*PPO_METHODS, "yang_sac_adapted"}:
        raise ValueError("Unknown implemented baseline")
    if preserve_rollout and method not in PPO_METHODS:
        raise ValueError("Preserving pending rollouts applies to PPO only")
    saved_engine=saved['metadata'].get('electrical_backend','python') if saved else 'python'
    saved_threads=saved['metadata'].get('envpool_threads',1) if saved else 1
    if saved and ((electrical_backend is not None and electrical_backend!=saved_engine) or
                  (envpool_threads is not None and envpool_threads!=saved_threads)):
        raise ValueError('Continuation electrical runtime differs')
    electrical_backend=saved_engine if electrical_backend is None else electrical_backend
    envpool_threads=saved_threads if envpool_threads is None else envpool_threads
    sampler = ScenarioSampler(spec, seed,electrical_backend,envpool_threads)
    try:
        if saved and saved["runner_state"]["training_source_hash"] != sampler.digest:
            raise ValueError("Continuation training source differs")
        output.mkdir(parents=True, exist_ok=False)
        save_provenance(output, sampler.digest)
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        started = time.monotonic()
        backend = sampler.next()
        spec = backend.scenario
        if hasattr(backend, "map_manifest"):
            (output/"map_manifest.json").write_text(json.dumps(backend.map_manifest, indent=2))
        adapter = RelativeActionAdapter(backend.baseline, 1)
        adjacency = ring(backend.n_agents)
        signals = backend.reset()
        if signals_unsafe(signals, spec.task):
            raise ValueError("Initial state violates task safety envelope")
        obs, raw = observations(signals, None, method, adjacency, adapter.command, spec.task.end_s,
                                spec.task.reference_hz, backend.voltage_base_v)
        if method in PPO_METHODS:
            config = PPOConfig(batch=batch, hidden=hidden or ((64, 64) if method == 'ippo_local' else (256, 256, 256)))
            if saved:
                resolved = dict(saved["metadata"]["algorithm"])
                resolved["hidden"] = tuple(resolved["hidden"])
                config = PPOConfig(**resolved)
            algorithm = IndependentPPO(backend.n_agents, obs.shape[-1], config, seed)
        else:
            config = SACConfig(batch=batch, capacity=replay_capacity or max(steps, batch), hidden=hidden or (128, 128, 128, 128))
            if saved:
                resolved = dict(saved["metadata"]["algorithm"])
                resolved["hidden"] = tuple(resolved["hidden"])
                config = SACConfig(**resolved)
            algorithm = IndependentSAC(backend.n_agents, obs.shape[-1], config, seed)
        metadata = dict(method=method, algorithm=asdict(config), scenario=spec.to_dict(),
                        rollout_steps=rollout_steps,
                        obs_dim=obs.shape[-1], n_agents=backend.n_agents, n_sources=backend.n_sources,
                        control_source_indices=backend.control_indices.tolist(),
                        training_source=sampler.metadata(), training_source_hash=sampler.digest,
                        scenario_hash=spec.digest, seed=seed, requested_joint_steps=steps,
                        assumptions=["relative_M_D_bounds_0.25_to_4", "action_smoothing_0.2",
                                     "fixed_ideal_ring_for_yang", "normalized_local_observations",
                                     "not_original_paper_H_droop_parameters", "fixed_initial_point_per_scenario"])
        if method == 'ippo_local':
            metadata['observation_contract'] = dict(
                version=1, features=list(FEATURES), scope='local_source_only_no_neighbors_no_global_mean',
                reference_hz=float(spec.task.reference_hz), voltage_base_v=float(backend.voltage_base_v),
                time_scale_s=float(spec.task.end_s),
            )
            metadata['reward_contract'] = dict(scope='per_agent_local_frequency_and_rocof',
                formula='-alpha(abs(f-reference))*(f-reference)^2 - 5*RoCoF^2',
                alpha_thresholds_hz=[.1, .2, .3], alpha_values=[100., 1000., 1500., 2000.],
                global_failure_penalty=False)
            metadata['assumptions'] = ['independent_actors_and_local_values_and_optimizers',
                'local_observations_local_rewards', 'no_communication_no_global_state',
                'relative_M_D_bounds_0.25_to_4', 'action_smoothing_0.2',
                'physical_episode_end_shared_by_all_agents']
        start_step = 0
        if saved:
            assert resume is not None
            metadata = dict(saved["metadata"])
            start_step = saved["runner_state"]["completed_joint_steps"]
            metadata.update(requested_joint_steps=start_step+steps, additional_joint_steps=steps,
                            resumed_from=str(resume.resolve()))
            metadata["resume_checkpoint_sha256"] = hashlib.sha256(resume.read_bytes()).hexdigest()
        metadata["segment_end_behavior"] = ("preserve_pending_rollout" if preserve_rollout else "flush_final_rollout") if method in PPO_METHODS else "per_step_SAC_update"
        if electrical_backend != 'python':
            metadata.update(electrical_backend=electrical_backend, envpool_threads=envpool_threads)
        (output/"resolved_config.json").write_text(json.dumps(metadata, indent=2))
        names = tuple(k for k in ("time", "frequency", "theta", "power", "voltage",
                                 "source_current_rms_a", "fault_active", "active_agents") if k in signals)
        history = {name: [signals[name][0].copy()] for name in names}
        buffer: dict[str, list] = {name: [] for name in ("obs", "raw", "logprob", "value", "reward", "next_value", "terminated", "truncated", "active_agents", "next_active_agents")}
        updates, episodes = [], []
        operating_agent_steps = 0
        if saved:
            from .checkpoint_state import restore_electrical_state, restore_sampler_state
            from .random_state import restore_random_state
            runtime = saved["runner_state"]
            if runtime.get("version") != 2 or start_step < 0:
                raise ValueError("Runner snapshot version/step differs")
            restore_sampler_state(sampler, runtime["sampler"])
            current = ScenarioSpec.from_dict(runtime["current_scenario"])
            if current.digest not in {cast(ScenarioSpec, s).digest for s in sampler.scenarios}:
                raise ValueError("Saved current scenario is absent from training source")
            backend = sampler.build_backend(current)
            sampler.cache[current.digest] = backend
            spec = current
            signals = restore_electrical_state(backend, runtime["electrical"])
            adapter = RelativeActionAdapter(backend.baseline, 1)
            command = runtime["command"].cpu().numpy()
            if command.shape != adapter.command.shape or not np.isfinite(command).all():
                raise ValueError("Saved action filter shape or values differ")
            adapter.command[:] = command
            obs = runtime["observation"].cpu().numpy().copy()
            raw = runtime["raw_observation"].cpu().numpy().copy()
            history = {k: [row.copy() for row in v.cpu().numpy()] for k, v in runtime["history"].items()}
            if (obs.shape != (1, backend.n_agents, metadata["obs_dim"])
                    or set(history) != set(names)
                    or any(not np.array_equal(history[k][-1], signals[k][0]) for k in names)):
                raise ValueError("Saved observations/history differ from restored electrical state")
            algorithm.load_training_state_dict(saved["learner_state"])
            if method in PPO_METHODS:
                pending = runtime.get("pending_rollout")
                if pending is None or set(pending) != set(buffer):
                    raise ValueError("PPO continuation needs its pending rollout")
                lengths = {len(v) for v in pending.values()}
                if len(lengths) != 1 or next(iter(lengths)) >= rollout_steps:
                    raise ValueError("Saved pending rollout lengths differ")
                buffer = {k: [tensor.cpu().numpy().copy() for tensor in v] for k, v in pending.items()}
            updates, episodes = json.loads(runtime["updates_json"]), json.loads(runtime["episodes_json"])
            operating_agent_steps = runtime["operating_agent_steps"]
            restore_random_state(runtime["random"])
        end_step = start_step+steps
        for step in range(start_step, end_step):
            operating_agent_steps += int(control_mask(signals).sum())
            if method in PPO_METHODS:
                assert isinstance(algorithm, IndependentPPO)
                sampled = algorithm.act(obs)
                action = sampled["action"]
            else:
                assert isinstance(algorithm, IndependentSAC)
                action = algorithm.act(obs) if step >= batch else np.random.uniform(-1, 1, adapter.command.shape)
            parameters = adapter.apply(action)
            successor = backend.advance(parameters)
            next_obs, next_raw = observations(successor, signals, method, adjacency, adapter.command, spec.task.end_s,
                                spec.task.reference_hz, backend.voltage_base_v)
            failed = bool(backend.plant.first_slip[0] >= 0)
            unsafe = signals_unsafe(successor, spec.task)
            deadline = bool(successor["time"][0] >= spec.task.end_s-1e-8)
            terminated = np.array([failed or unsafe or deadline])
            if method in PPO_METHODS:
                assert isinstance(algorithm, IndependentPPO)
                reward = (local_rewards(next_raw, control_mask(successor), spec.task.reference_hz)
                          if method == 'ippo_local' else
                          kang_reward(next_raw, active_agents=control_mask(successor))-float(failed or unsafe))
                next_value = algorithm.act(next_obs, deterministic=True)["value"]
                record = dict(obs=obs, raw=sampled["raw"], logprob=sampled["logprob"], value=sampled["value"],
                              reward=reward.astype(np.float32), next_value=next_value,
                              terminated=terminated, truncated=np.array([False]),
                              active_agents=control_mask(signals), next_active_agents=control_mask(successor))
                for key, value in record.items():
                    buffer[key].append(value.copy())
                if len(buffer["reward"]) >= rollout_steps or (step == end_step-1 and not preserve_rollout):
                    updates.append(dict(step=step+1, **algorithm.update({k: np.stack(v) for k, v in buffer.items()})))
                    for value in buffer.values():
                        value.clear()
            else:
                assert isinstance(algorithm, IndependentSAC)
                frequency_omega = 2*np.pi*(control_signals(successor)["frequency"]-60)
                offsets = parameters-backend.baseline
                reward = yang_reward(frequency_omega, adjacency, offsets, control_mask(successor)).astype(np.float32)
                for i, agent in enumerate(algorithm.agents):
                    if not control_mask(signals)[0, i]:
                        continue
                    local_terminal = terminated[0] or not control_mask(successor)[0, i]
                    agent.replay.add(obs[0, i], action[0, i], reward[0, i], next_obs[0, i], local_terminal)
                    if agent.replay.size >= batch:
                        updates.append(dict(step=step+1, agent=i, **agent.update()))
            for key in history:
                history[key].append(successor[key][0].copy())
            signals, obs, raw = successor, next_obs, next_raw
            if terminated[0]:
                tr = Trace(time=np.asarray(history['time']), frequency=np.asarray(history['frequency']),
                           theta=np.asarray(history['theta']), power_w=np.asarray(history['power']),
                           voltage_v=np.asarray(history["voltage"]) if "voltage" in history else None,
                           current_rms_a=np.asarray(history["source_current_rms_a"]) if "source_current_rms_a" in history else None,
                           fault_active=np.asarray(history["fault_active"]) if "fault_active" in history else None,
                           active_agents=np.asarray(history["active_agents"]) if "active_agents" in history else None)
                fault = next((e for e in spec.events if e.kind == "three_phase_ground_fault"), None)
                cleared = fault is None or bool(np.all(backend.plant.actual_open[0] >= 0))
                slip_s = float(backend.plant.first_slip[0]) if failed else None
                episodes.append(dict(step=step+1, scenario_id=spec.scenario_id,
                                     **score(tr, spec.task, first_slip_s=slip_s, cleared=cleared)))
                backend = sampler.next(completed_joint_steps=step+1)
                spec = backend.scenario
                signals = backend.reset()
                adapter = RelativeActionAdapter(backend.baseline, 1)
                obs, raw = observations(signals, None, method, adjacency, adapter.command, spec.task.end_s,
                                spec.task.reference_hz, backend.voltage_base_v)
                history = {name: [signals[name][0].copy()] for name in history}
            if progress_interval and ((step + 1) % progress_interval == 0 or step + 1 == end_step):
                print(json.dumps(dict(method=method, joint_steps=step + 1, target_joint_steps=end_step,
                    agent_steps=operating_agent_steps, episodes=len(episodes),
                    last_update=updates[-1] if updates else None,
                    wall_seconds=time.monotonic() - started)), flush=True)
        if method in PPO_METHODS:
            learner = algorithm.training_state_dict()
            checkpoint = dict(policies=learner["policies"], optimizers=learner["optimizers"], learner_state=learner,
                              restoration_scope="exact_fast_PPO_runner_continuation_with_pending_rollout")
        else:
            learner = algorithm.training_state_dict()
            checkpoint = dict(agents=learner["agents"], learner_state=learner,
                              restoration_scope="exact_fast_SAC_runner_continuation")
        if spec.map_id in {"GRID118-A54", "GRID33-K2", "GRID33-K2-TIE"} or hasattr(backend,'electrical_snapshot'):
            from .checkpoint_state import electrical_state, sampler_state
            from .random_state import capture_random_state
            checkpoint["runner_state"] = dict(version=2, completed_joint_steps=end_step,
                implementation_source_sha256=continuation_source_hashes(),
                current_scenario=spec.to_dict(), training_source_hash=sampler.digest,
                electrical=electrical_state(backend), sampler=sampler_state(sampler),
                random=capture_random_state(), command=torch.from_numpy(adapter.command.copy()),
                observation=torch.from_numpy(obs.copy()), raw_observation=torch.from_numpy(raw.copy()),
                history={name: torch.from_numpy(np.asarray(values)) for name, values in history.items()},
                updates_json=json.dumps(updates, allow_nan=False), episodes_json=json.dumps(episodes, allow_nan=False),
                operating_agent_steps=operating_agent_steps,
                pending_rollout={k: [torch.from_numpy(v.copy()) for v in values] for k, values in buffer.items()}
                                 if method in PPO_METHODS else None)
        else:
            checkpoint["restoration_scope"] = "learner_only_39_electrical_snapshot_not_yet_qualified"
        if electrical_backend == 'envpool':
            checkpoint['restoration_scope'] = 'exact_EnvPool_physics_and_benchmark_runner_continuation'
        torch.save(dict(metadata=metadata, **checkpoint), output/"checkpoint.pt")
        report = dict(method=method, joint_steps=end_step, additional_joint_steps=steps, agent_steps=operating_agent_steps,
                      nominal_agent_slots=end_step*backend.n_agents,
                      pending_rollout_steps=len(buffer["reward"]) if method in PPO_METHODS else 0,
                      wall_seconds=time.monotonic()-started, updates=updates, episodes=episodes,
                      sampled_scenarios=sampler.sampled_ids,
                      scenario_sampling_history=sampler.sample_history,
                      status="training_execution_only_not_test_performance")
        (output/"training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return report
    finally:
        sampler.close()


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--method", choices=["kang_ppo_adapted", "yang_sac_adapted", "ippo_local"], required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--rollout", type=int)
    parser.add_argument("--hidden", type=int, nargs="+")
    parser.add_argument("--electrical-backend", choices=("python","envpool"))
    parser.add_argument("--envpool-threads", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--replay-capacity", type=int)
    parser.add_argument("--preserve-rollout", action="store_true")
    args = parser.parse_args()
    result = train(read_training_source(args.scenario), args.method, args.steps, args.output,
                   args.seed, args.rollout, args.batch, tuple(args.hidden) if args.hidden else None,
                   args.resume, args.replay_capacity, args.preserve_rollout, args.electrical_backend,args.envpool_threads)
    print(json.dumps({k: v for k, v in result.items() if k not in {"episodes", "updates"}}, indent=2))


if __name__ == "__main__":
    main()
