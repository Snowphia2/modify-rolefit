"""官方TD-MPC2在IEEE118的本地连续控制验证；短训练不作为性能结论。"""

import argparse
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, cast

import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]


def rollout(backend: Any, scenario: Any, models: list[Any] | None, seed: int) -> dict[str, np.ndarray]:
    from vsg_bench.controllers import RelativeActionAdapter
    from vsg_bench.ippo import local_observations, local_rewards
    from vsg_bench.signals import control_mask, control_signals
    rng = np.random.default_rng(seed)
    signals = backend.reset()
    adapter = RelativeActionAdapter(backend.baseline, 1)
    obs, _ = local_observations(signals, None, adapter.command, scenario.task.end_s,
                                scenario.task.reference_hz, backend.voltage_base_v)
    output = {k: [] for k in ('observations', 'actions', 'parameters', 'rewards', 'frequency', 'time')}
    output['observations'].append(obs[0])
    output['frequency'].append(control_signals(signals)['frequency'][0])
    output['time'].append(signals['time'][0])
    for step in range(round(scenario.task.end_s/scenario.decision_s)):
        if models is None:
            action = rng.uniform(-.2, .2, (1, backend.n_agents, 2)).astype(np.float32)
        else:
            action = np.stack([model.act(torch.tensor(obs[0,i]), t0=step==0, eval_mode=True).numpy()
                               for i,model in enumerate(models)])[None]
        assert action.shape == (1, backend.n_agents, 2) and np.isfinite(action).all()
        parameters = adapter.apply(action)
        successor = backend.advance(parameters)
        next_obs, raw = local_observations(successor, signals, adapter.command, scenario.task.end_s,
                                          scenario.task.reference_hz, backend.voltage_base_v)
        reward = local_rewards(raw, control_mask(successor), scenario.task.reference_hz)
        for key,value in [('observations',next_obs[0]), ('actions',action[0]), ('parameters',parameters[0]),
                          ('rewards',reward[0]), ('frequency',control_signals(successor)['frequency'][0]),
                          ('time',successor['time'][0])]:
            output[key].append(value.copy() if isinstance(value,np.ndarray) else value)
        signals, obs = successor, next_obs
    return {k:np.asarray(v) for k,v in output.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    upstream = args.upstream.resolve()
    sys.path.insert(0, str(upstream / 'tdmpc2'))
    sys.path.insert(0, str(ROOT / 'packages/fast-om'))
    from common.parser import cfg_to_dataclass
    from vsg_bench.backends import ElectricalBackend
    from vsg_bench.ippo import FEATURES
    from vsg_bench.specs import ScenarioSpec
    spec = importlib.util.spec_from_file_location('official_tdmpc2', upstream / 'tdmpc2/tdmpc2.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module = cast(Any, module)
    if not torch.cuda.is_available():
        raise RuntimeError('This exact upstream revision requires CUDA')
    torch.manual_seed(11)
    np.random.seed(11)
    torch.set_num_threads(2)
    scenario = ScenarioSpec.read(ROOT / 'packages/fast-om/vsg_bench/configs/ieee118_load_pulse_interface_probe_v1.json')
    backend = ElectricalBackend(scenario)
    data = rollout(backend, scenario, None, 11)
    assert backend.n_agents == 54 and data['observations'].shape == (101, 54, 8)
    np.savez_compressed(args.output / 'training_trajectory.npz', **data)
    results, identities, models = [], [], []
    config = OmegaConf.load(upstream / 'tdmpc2/config.yaml')
    assert isinstance(config, DictConfig)
    values = dict(task='ieee118-local-probe', obs='state', multitask=False, task_dim=0,
        obs_shape={'state': [8]}, action_dim=2, episode_length=100,
        horizon=3, batch_size=4, num_samples=64, num_elites=8, num_pi_trajs=8,
        iterations=2, num_q=2, latent_dim=128, mlp_dim=128, enc_dim=128,
        compile=False, episodic=False, bin_size=.2, seed=11)
    for key,value in values.items():
        config[key] = value
    cfg = cfg_to_dataclass(config)
    for agent in range(backend.n_agents):
        model = module.TDMPC2(cfg)
        identities.append((id(model), id(model.optim), id(model.pi_optim), next(model.parameters()).data_ptr()))
        starts = [0, 18, 38, 70]
        obs = torch.tensor(np.stack([data['observations'][t:t+4,agent] for t in starts]),device='cuda').transpose(0,1)
        actions = torch.tensor(np.stack([data['actions'][t:t+3,agent] for t in starts]),device='cuda').transpose(0,1)
        rewards = torch.tensor(np.stack([data['rewards'][t:t+3,agent,None] for t in starts]),device='cuda').transpose(0,1)
        terminated = torch.zeros_like(rewards)
        class Buffer:
            def sample(self):
                return obs,actions,rewards,terminated,None
        before = {name:p.detach().clone() for name,p in model.model.named_parameters()}
        metrics = model.update(Buffer())
        assert all(torch.isfinite(v).all() for v in metrics.values())
        changed = [name for name,p in model.model.named_parameters() if not torch.equal(before[name],p)]
        assert changed and all(torch.isfinite(p).all() for p in model.model.parameters())
        model.save(args.output / f'agent{agent:02}.pt')
        results.append(dict(agent=agent, changed_parameters=len(changed), metrics={k:float(v) for k,v in metrics.items()}))
        models.append(model)
        print(f'{agent+1}/54 official TD-MPC2 local update OK',flush=True)
    assert all(len({ids[i] for ids in identities})==54 for i in range(4))
    hashes = [p.detach().clone() for model in models for p in model.model.parameters()]
    frozen = rollout(backend, scenario, models, 11)
    np.savez_compressed(args.output / 'frozen_trajectory.npz', **frozen)
    after = [p for model in models for p in model.model.parameters()]
    assert all(torch.equal(a,b) for a,b in zip(hashes,after,strict=True))
    assert np.isfinite(frozen['frequency']).all() and frozen['parameters'].shape==(100,54,2)
    version = subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()
    summary: dict[str,Any] = dict(upstream_commit=version, torch=torch.__version__, scenario=asdict(scenario),
        agents=54, local_observation_features=FEATURES, obs_dim=8, action_dim=2,
        updates_per_agent=1, real_training_joint_steps=100, frozen_joint_steps=100,
        official_algorithm_code_modified=False, independent_models_and_optimizers=True,
        execution_information='local source only, no neighbors or global state',
        action='native continuous [-1,1]^2 -> existing RelativeActionAdapter -> physical M/D',
        frozen_parameters_unchanged=True, pretrained_for_power_grid=False, performance_claim=False,
        maximum_frequency_error_hz=float(np.abs(frozen['frequency']-scenario.task.reference_hz).max()),
        results=results)
    (args.output/'validation.json').write_text(json.dumps(summary,indent=2))
    print(args.output/'validation.json',flush=True)


if __name__=='__main__':
    main()
