"""冻结SUMO评估：统一环境工厂，策略、补偿和诊断各自通过接口连接。"""

from collections.abc import Callable
from dataclasses import asdict, replace
import csv
import json
from pathlib import Path
import time
from typing import Any, Protocol, cast
import xml.etree.ElementTree as ET

import numpy as np
import torch
from mmarl.framework.core.configs.env_id import SumoInterfaceFactory
from mmarl.framework.core.runtime.plugins.core.snapshot.sources import capture_sources
from mmarl.framework.envs.sumo.mmarl.config import SumoEnvConfig
from mmarl_custom.learning.frozen_policy import (FixedSignalPolicy, FrozenPolicy, Policy, PolicySpec, file_hash)
from .diagnostics import TrafficDiagnostics
from .contracts import TrafficEnvironment


class ActionModifier(Protocol):
    def before_step(self, actions: np.ndarray, available: list[np.ndarray]) -> np.ndarray: ...
    def close(self) -> dict[str, Any]: ...


@torch.no_grad()
def evaluate_episode(method: str, seed: int, output: Path, seconds: int,
                     env_config: SumoEnvConfig, policy_spec: PolicySpec,
                     modifier_factory: Callable[[TrafficEnvironment, Path], ActionModifier] | None = None,
                     diagnostics: bool = False) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    checkpoint = policy_spec.checkpoint
    config = policy_spec.config()
    if checkpoint:
        config_env = config['env_args']
        expected = env_config.to_harl_env_args()
        for key in ('net_file', 'route_file', 'begin_time', 'delta_time', 'yellow_time',
                    'min_green', 'max_green', 'enforce_max_green', 'time_to_teleport'):
            if config_env[key] != expected[key]:
                raise ValueError(f'Training/evaluation mismatch for {key}')
    cfg = replace(env_config,
        num_seconds=seconds, fixed_ts=checkpoint is None, trajectory_dir=None,
        sumo_warnings=True, additional_sumo_cmd=(
            '--no-step-log true --duration-log.disable true '
            f'--summary-output {output / "summary.xml"} '
            f'--tripinfo-output {output / "tripinfo.xml"} --tripinfo-output.write-unfinished true '
            f'--error-log {output / "sumo_warnings.log"}'
        ),
    )
    files = [Path(cfg.net_file), Path(cfg.route_file)]
    (output / 'evaluation_config.json').write_text(json.dumps(dict(
        method=method, seed=seed, env_cfg=asdict(cfg), policy=asdict(policy_spec),
    ), default=str, indent=2))
    if policy_spec.config_file is not None:
        files.append(policy_spec.config_file)
    if checkpoint is not None:
        files.extend(sorted(checkpoint.glob('*.pt')))
    capture_sources(output / 'source_snapshot', ('mmarl_custom', 'mmarl', 'harl', 'sumo_rl'), files)
    rows = []
    queued = []
    actions_history = []
    hashes = {}
    started = time.monotonic()
    env = cast(TrafficEnvironment, SumoInterfaceFactory().create_env(cfg))
    observer = None
    compensator = None
    compensation_summary = None
    try:
        # 公共接口reset会递增seed；最终SUMO种子与历史评估保持一致。
        env.seed(seed - 1)
        obs, _, available = env.reset()
        if diagnostics:
            observer = TrafficDiagnostics(env, output)
        if modifier_factory is not None:
            compensator = modifier_factory(env, output)
        frozen = FrozenPolicy(policy_spec, env.observation_space, env.action_space) if checkpoint else None
        policy: Policy = frozen if frozen is not None else FixedSignalPolicy()
        hashes = frozen.hashes if frozen is not None else {}
        initial = env.queues()
        for _ in range(cfg.max_cycles):
            actions = policy.act(obs, available)
            if compensator is not None:
                actions = compensator.before_step(actions, available)
            if observer is not None:
                observer.request(actions.tolist())
            obs, _, _, done, infos, available = env.step(list(actions.reshape(-1, 1)))
            if observer is not None:
                observer.sample()
            q = env.queues()
            queued.append(q)
            actions_history.append(actions.copy())
            info = infos[0]
            rows.append(dict(time_s=env.root_env.sim_step, controlled_queue=float(q.sum()),
                             network_halting=info['system_total_stopped'],
                             running=info['system_total_running'], pending=info['system_total_backlogged'],
                             arrived=info['system_total_arrived'], departed=info['system_total_departed'],
                             current_waiting_sum_s=info['system_total_waiting_time']))
            if any(done):
                break
        assert len(rows) == seconds // cfg.delta_time and rows[-1]['time_s'] == cfg.begin_time + seconds
        np.savez_compressed(output / 'trajectory.npz', queued=np.asarray([initial, *queued]),
                            actions=np.asarray(actions_history), agents=np.asarray(env.agents),
                            seed=seed, times=np.asarray([cfg.begin_time, *[r['time_s'] for r in rows]]))
    finally:
        try:
            if observer is not None:
                observer.close()
            if compensator is not None:
                compensation_summary = compensator.close()
        finally:
            env.close()
    if frozen is not None:
        frozen.verify_checkpoint()
    with (output / 'traffic.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    trips = ET.parse(output / 'tripinfo.xml').getroot().findall('tripinfo')
    completed = [trip for trip in trips if float(trip.attrib['arrival']) >= 0]
    steps = ET.parse(output / 'summary.xml').getroot().findall('step')
    result: dict[str, Any] = dict(method=method, seed=seed, seconds=seconds, decision_steps=len(rows),
                  controlled_queue_mean=float(np.mean([r['controlled_queue'] for r in rows])),
                  network_halting_mean=float(np.mean([r['network_halting'] for r in rows])),
                  network_halting_peak=max(r['network_halting'] for r in rows),
                  completed=len(completed), unfinished_inserted=len(trips)-len(completed),
                  end_pending=rows[-1]['pending'], departed=rows[-1]['departed'],
                  end_running=rows[-1]['running'],
                  completed_mean_duration_s=float(np.mean([float(t.attrib['duration']) for t in completed])) if completed else None,
                  completed_mean_time_loss_s=float(np.mean([float(t.attrib['timeLoss']) for t in completed])) if completed else None,
                  collisions=max(int(s.attrib['collisions']) for s in steps),
                  teleports=max(int(s.attrib['teleports']) for s in steps),
                  wall_seconds=time.monotonic()-started, checkpoint_sha256=hashes,
                  network_sha256=file_hash(Path(cfg.net_file)), route_sha256=file_hash(Path(cfg.route_file)),
                  agents=env.agents, deterministic=True, training_performed=False)
    assert rows[-1]['departed'] == len(completed) + rows[-1]['running']
    if compensation_summary is not None:
        result['compensation'] = compensation_summary
    (output / 'result.json').write_text(json.dumps(result, indent=2))
    return result

