"""Real electrical MAPPO training with four observation/reward ablations."""
from __future__ import annotations

import argparse
import hashlib
import random
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .algorithms.mappo import MAPPOPolicy, MAPPORollout, PPOConfig
from .backends import ElectricalBackend
from .controllers import RelativeActionAdapter
from .metrics import Trace, score, signals_unsafe
from .modeling import ModelingConfig, ModelingState, PROFILES
from .provenance import save_provenance
from .specs import ScenarioSpec
from .suite import Suite
from .sampling import ScenarioSampler, read_training_source, TrainingCurriculum
from .signals import control_mask


def continuation_source_hashes() -> dict:
    root = Path(__file__).resolve().parent
    names = ("train_mappo.py", "algorithms/mappo.py", "../openmodelica_vsg/marl/mappo.py",
             "modeling.py", "modeling_checkpoint.py", "features.py", "signals.py", "controllers.py",
             "sampling.py", "metrics.py", "checkpoint_state.py", "random_state.py")
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def train(spec: ScenarioSpec | Suite | TrainingCurriculum, method: str, steps: int, output: Path, seed: int | None = None,
          rollout_steps: int | None = None, batch: int | None = None, hidden_dim: int | None = None,
          gamma: float | None = None, deviation_window_s: float | None = None,
          resume: Path | None = None, preserve_rollout: bool = False, information_mode: str | None = None,
          electrical_backend: str | None = None, envpool_threads: int | None = None) -> dict:
    saved = torch.load(resume, map_location="cpu", weights_only=True) if resume is not None else None
    options = dict(seed=seed, rollout_steps=rollout_steps, batch=batch, hidden_dim=hidden_dim,
                   gamma=gamma, deviation_window_s=deviation_window_s, information_mode=information_mode)
    defaults = dict(seed=7, rollout_steps=128, batch=128, hidden_dim=128, gamma=.99, deviation_window_s=.2, information_mode="legacy")
    if saved:
        runtime = saved.get("runner_state", {})
        if (saved["metadata"]["method"] != method or runtime.get("version") != 1
                or runtime.get("implementation_source_sha256") != continuation_source_hashes()):
            raise ValueError("MAPPO continuation checkpoint method/version/sources differ")
        defaults = saved["metadata"]["runner_config"]
        if any(value is not None and value != defaults[key] for key, value in options.items()):
            raise ValueError("MAPPO continuation cannot override saved configuration")
    resolved = {key: defaults[key] if value is None else value for key, value in options.items()}
    seed, rollout_steps, batch, hidden_dim, gamma, deviation_window_s, information_mode = (resolved[key] for key in options)
    if method not in PROFILES or min(steps, rollout_steps, batch, hidden_dim) <= 0:
        raise ValueError("Invalid MAPPO method or budget")
    saved_engine=saved['metadata'].get('electrical_backend','python') if saved else 'python'
    saved_threads=saved['metadata'].get('envpool_threads',1) if saved else 1
    if saved and ((electrical_backend is not None and electrical_backend!=saved_engine) or
                  (envpool_threads is not None and envpool_threads!=saved_threads)):
        raise ValueError('Continuation electrical runtime differs')
    electrical_backend=saved_engine if electrical_backend is None else electrical_backend
    envpool_threads=saved_threads if envpool_threads is None else envpool_threads
    sampler = ScenarioSampler(spec, seed,electrical_backend,envpool_threads)
    if saved and runtime["training_source_hash"] != sampler.digest:
        raise ValueError("MAPPO continuation training source differs")
    output.mkdir(parents=True, exist_ok=False)
    save_provenance(output, sampler.digest)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    start = time.monotonic()
    try:
        backend = sampler.next()
        spec = backend.scenario
        if hasattr(backend, "map_manifest"):
            (output/"map_manifest.json").write_text(json.dumps(backend.map_manifest, indent=2))
        obs_mode, reward_mode = PROFILES[method]
        modeling_config = ModelingConfig(observation=obs_mode, reward=reward_mode,
                                         gamma=gamma, deviation_window_s=deviation_window_s,
                                         context_version=2 if backend.n_sources != backend.n_agents else 1,
                                         information_mode=information_mode)
        builder = ModelingState(backend, modeling_config)
        adapter = RelativeActionAdapter(backend.baseline, 1, modeling_config.action_factor,
                                        modeling_config.action_smoothing)
        signals = backend.reset()
        if signals_unsafe(signals, spec.task):
            raise ValueError("Initial state violates task safety envelope")
        obs, state = builder.observe(signals, adapter.command)
        policy = MAPPOPolicy(obs.shape[-1], state.shape[-1], backend.n_agents, hidden_dim)
        initial = hashlib.sha256()
        parameter_shapes = {}
        for name, parameter in policy.named_parameters():
            initial.update(name.encode())
            initial.update(parameter.detach().cpu().numpy().tobytes())
            parameter_shapes[name] = list(parameter.shape)
        capacity = dict(parameter_count=sum(p.numel() for p in policy.parameters()),
                        parameter_shapes=parameter_shapes, initial_parameter_sha256=initial.hexdigest())
        optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
        ppo = PPOConfig(gamma=gamma, minibatch_size=batch, epochs=4)
        metadata = dict(rollout_steps=rollout_steps, runner_config=resolved, method=method, scenario=spec.to_dict(), scenario_hash=spec.digest, seed=seed,
                        training_source=sampler.metadata(), training_source_hash=sampler.digest,
                        n_agents=backend.n_agents, n_sources=backend.n_sources,
                        control_source_indices=backend.control_indices.tolist(),
                        obs_dim=obs.shape[-1], state_dim=state.shape[-1],
                        hidden_dim=hidden_dim, capacity=capacity, algorithm=asdict(ppo), modeling=builder.metadata(),
                        baseline_parameters=backend.baseline.tolist(), requested_joint_steps=steps,
                        assumptions=["shared_actor_central_team_value", "ideal_current_context",
                                     "relative_M_D_0.25_to_4", "no_future_event_schedule"])
        start_step = 0
        if saved:
            metadata = dict(saved["metadata"])
            start_step = runtime["completed_joint_steps"]
            if type(start_step) is not int or start_step < 0:
                raise ValueError("MAPPO continuation progress is invalid")
            metadata.update(requested_joint_steps=start_step+steps, additional_joint_steps=steps,
                            resumed_from=str(resume.resolve()),
                            resume_checkpoint_sha256=hashlib.sha256(resume.read_bytes()).hexdigest())
        metadata["segment_end_behavior"] = "preserve_pending_rollout" if preserve_rollout else "flush_final_rollout"
        if electrical_backend!='python': metadata.update(electrical_backend=electrical_backend,envpool_threads=envpool_threads)
        (output/"resolved_config.json").write_text(json.dumps(metadata, indent=2))
        names = tuple(k for k in ("time", "frequency", "theta", "power", "voltage",
                                 "source_current_rms_a", "fault_active", "active_agents") if k in signals)
        history = {name: [signals[name][0].copy()] for name in names}
        fields = ("observations", "states", "raw_actions", "logprobs", "values", "rewards",
                  "next_values", "terminated", "truncated", "active_agents", "operating_sources")
        buffer = {key: [] for key in fields}
        updates, episodes = [], []
        operating_agent_steps = 0
        if saved:
            from .checkpoint_state import restore_electrical_state, restore_sampler_state
            from .modeling_checkpoint import restore_modeling_state
            from .random_state import restore_random_state
            restore_sampler_state(sampler, runtime["sampler"])
            current = ScenarioSpec.from_dict(runtime["current_scenario"])
            if current.digest not in {s.digest for s in sampler.scenarios}:
                raise ValueError("Saved current scenario is absent from training source")
            backend = sampler.build_backend(current)
            sampler.cache[current.digest] = backend
            spec = current
            signals = restore_electrical_state(backend, runtime["electrical"])
            adapter = RelativeActionAdapter(backend.baseline, 1, modeling_config.action_factor,
                                            modeling_config.action_smoothing)
            command = runtime["command"].cpu().numpy()
            if command.shape != adapter.command.shape or not np.isfinite(command).all():
                raise ValueError("Saved action filter shape or values differ")
            adapter.command[:] = command
            builder = ModelingState(backend, modeling_config)
            restore_modeling_state(builder, runtime["modeling"])
            obs = runtime["observation"].cpu().numpy().copy()
            state = runtime["critic_state"].cpu().numpy().copy()
            expected_obs, expected_state = builder.observe(signals, adapter.command)
            history = {k: [row.copy() for row in v.cpu().numpy()] for k, v in runtime["history"].items()}
            if (not np.array_equal(obs, expected_obs) or not np.array_equal(state, expected_state)
                    or set(history) != set(names)
                    or any(not np.array_equal(history[k][-1], signals[k][0]) for k in names)):
                raise ValueError("Saved MAPPO observations/history differ from restored state")
            pending = runtime["pending_rollout"]
            lengths = {len(v) for v in pending.values()}
            if set(pending) != set(buffer) or len(lengths) != 1 or next(iter(lengths)) >= rollout_steps:
                raise ValueError("Saved MAPPO rollout fields/lengths differ")
            buffer = {k: [tensor.cpu().numpy().copy() for tensor in v] for k, v in pending.items()}
            policy.load_state_dict(saved["policy"])
            optimizer.load_state_dict(saved["optimizer"])
            updates, episodes = json.loads(runtime["updates_json"]), json.loads(runtime["episodes_json"])
            operating_agent_steps = runtime["operating_agent_steps"]
            restore_random_state(runtime["random"])
        end_step = start_step+steps
        for step in range(start_step, end_step):
            operating_agent_steps += int(control_mask(signals).sum())
            before_d, before_normal = builder.history.d, builder.history.normal
            action, raw, logprob, value = policy.act(torch.from_numpy(obs), torch.from_numpy(state))
            applied = adapter.apply(action.numpy())
            successor = backend.advance(applied)
            next_obs, next_state = builder.observe(successor, adapter.command)
            slipped = bool(backend.plant.first_slip[0] >= 0)
            unsafe = signals_unsafe(successor, spec.task)
            deadline = bool(successor["time"][0] >= spec.task.end_s-1e-8)
            fault = next((e for e in spec.events if e.kind == "three_phase_ground_fault"), None)
            cleared = fault is None or bool(np.all(backend.plant.actual_open[0] >= 0))
            failure = slipped or unsafe or (deadline and (not cleared or not builder.history.normal))
            term = np.array([slipped or unsafe or deadline])
            reward = builder.reward(signals, successor, before_d, before_normal, bool(term[0]), failure)
            next_value = policy.value(torch.from_numpy(next_state)).numpy()
            record = dict(observations=obs, states=state, raw_actions=raw.numpy(),
                          logprobs=logprob.numpy(), values=value.numpy(), rewards=reward,
                          next_values=next_value, terminated=term, truncated=np.array([False]),
                          active_agents=control_mask(signals), operating_sources=signals["active_agents"])
            for key in fields:
                buffer[key].append(record[key].copy())
            if len(buffer["rewards"]) >= rollout_steps or (step == end_step-1 and not preserve_rollout):
                rollout = MAPPORollout(**{key: torch.from_numpy(np.stack(values)) for key, values in buffer.items()})
                updates.append(dict(step=step+1, **policy.update(rollout, optimizer, ppo)))
                for values in buffer.values():
                    values.clear()
            for name in names:
                history[name].append(successor[name][0].copy())
            signals, obs, state = successor, next_obs, next_state
            if term[0]:
                tr = Trace(*(np.asarray(history[name]) for name in ("time", "frequency", "theta", "power")),
                           voltage_v=np.asarray(history["voltage"]) if "voltage" in history else None,
                           current_rms_a=np.asarray(history["source_current_rms_a"]) if "source_current_rms_a" in history else None,
                           fault_active=np.asarray(history["fault_active"]) if "fault_active" in history else None,
                           active_agents=np.asarray(history["active_agents"]) if "active_agents" in history else None)
                slip_s = float(backend.plant.first_slip[0]) if slipped else None
                episodes.append(dict(step=step+1, scenario_id=spec.scenario_id,
                                     **score(tr, spec.task, first_slip_s=slip_s, cleared=cleared)))
                backend = sampler.next(completed_joint_steps=step+1)
                spec = backend.scenario
                signals = backend.reset()
                adapter = RelativeActionAdapter(backend.baseline, 1, modeling_config.action_factor,
                                                modeling_config.action_smoothing)
                builder = ModelingState(backend, modeling_config)
                obs, state = builder.observe(signals, adapter.command)
                history = {name: [signals[name][0].copy()] for name in names}
        checkpoint = dict(metadata=metadata, policy=policy.state_dict(), optimizer=optimizer.state_dict(),
                          restoration_scope="learner_only_39_electrical_snapshot_not_yet_qualified")
        if spec.map_id in {"GRID118-A54", "GRID33-K2", "GRID33-K2-TIE"} or hasattr(backend,'electrical_snapshot'):
            from .checkpoint_state import electrical_state, sampler_state
            from .modeling_checkpoint import modeling_state
            from .random_state import capture_random_state
            checkpoint["restoration_scope"] = "exact_fast_MAPPO_runner_with_causal_windows_and_pending_rollout"
            checkpoint["runner_state"] = dict(version=1, completed_joint_steps=end_step,
                implementation_source_sha256=continuation_source_hashes(),
                current_scenario=spec.to_dict(), training_source_hash=sampler.digest,
                electrical=electrical_state(backend), sampler=sampler_state(sampler), modeling=modeling_state(builder),
                random=capture_random_state(), command=torch.from_numpy(adapter.command.copy()),
                observation=torch.from_numpy(obs.copy()), critic_state=torch.from_numpy(state.copy()),
                history={name: torch.from_numpy(np.asarray(values)) for name, values in history.items()},
                updates_json=json.dumps(updates, allow_nan=False), episodes_json=json.dumps(episodes, allow_nan=False),
                operating_agent_steps=operating_agent_steps,
                pending_rollout={k: [torch.from_numpy(v.copy()) for v in values] for k, values in buffer.items()})
        if electrical_backend=='envpool': checkpoint['restoration_scope']='exact_EnvPool_physics_and_benchmark_runner_continuation'
        torch.save(checkpoint, output/"checkpoint.pt")
        report = dict(method=method, joint_steps=end_step, additional_joint_steps=steps, agent_steps=operating_agent_steps,
                      pending_rollout_steps=len(buffer["rewards"]),
                      nominal_agent_slots=end_step*backend.n_agents,
                      simulated_s=end_step*spec.decision_s, wall_seconds=time.monotonic()-start,
                      updates=updates, episodes=episodes,
                      sampled_scenarios=sampler.sampled_ids,
                      scenario_sampling_history=sampler.sample_history,
                      status="training_execution_only_not_test_performance")
        (output/"training_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return report
    except Exception as error:
        (output/"invalid.json").write_text(json.dumps(dict(type=type(error).__name__, error=str(error)), indent=2))
        raise
    finally:
        sampler.close()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--method", choices=list(PROFILES), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--rollout", type=int)
    parser.add_argument("--hidden-dim", type=int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--deviation-window", type=float)
    parser.add_argument("--information-mode", choices=["legacy", "common_causal"])
    parser.add_argument("--electrical-backend", choices=("python","envpool"))
    parser.add_argument("--envpool-threads", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--preserve-rollout", action="store_true")
    args = parser.parse_args()
    report = train(read_training_source(args.scenario), args.method, args.steps, args.output,
                   args.seed, args.rollout, args.batch, args.hidden_dim, args.gamma, args.deviation_window,
                   args.resume, args.preserve_rollout, args.information_mode,args.electrical_backend,args.envpool_threads)
    print(json.dumps({k: v for k, v in report.items() if k not in {"episodes", "updates"}}, indent=2))


if __name__ == "__main__":
    main()
