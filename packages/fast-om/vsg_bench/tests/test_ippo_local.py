"""Local IPPO isolation, real electrical training, continuation and evaluation."""

import copy
import json

import numpy as np
import torch

from vsg_bench.algorithms.ppo import IndependentPPO, PPOConfig
from vsg_bench.controllers import FixedController
from vsg_bench.evaluate import evaluate
from vsg_bench.ippo import local_observations, local_rewards
from vsg_bench.specs import EventSpec, ScenarioSpec, TaskSpec
from vsg_bench.tests.test_ppo_resume import equal
from vsg_bench.train import train


def test_other_agent_measurements_do_not_change_local_observation_or_reward():
    signals = dict(time=np.array([.1]), frequency=np.array([[60.01, 59.98]]),
                   theta=np.array([[.1, .2]]), power=np.array([[1e6, 2e6]]),
                   source_voltage=np.array([[22000., 21000.]]), active_agents=np.ones((1, 2), bool))
    previous = copy.deepcopy(signals)
    previous['time'][:] = .09
    previous['frequency'][:] = 60.
    original, raw = local_observations(signals, previous, np.zeros((1, 2, 2)), 1.)
    changed = copy.deepcopy(signals)
    for name in ('frequency', 'theta', 'power', 'source_voltage'):
        changed[name][0, 1] *= 2
    altered, altered_raw = local_observations(changed, previous, np.zeros((1, 2, 2)), 1.)
    assert original.shape == (1, 2, 8)
    np.testing.assert_array_equal(original[:, 0], altered[:, 0])
    np.testing.assert_array_equal(local_rewards(raw, signals['active_agents'])[:, 0],
                                  local_rewards(altered_raw, signals['active_agents'])[:, 0])


def test_local_reward_update_does_not_change_other_agent_parameters():
    learner = IndependentPPO(2, 8, PPOConfig(hidden=(8,), epochs=1, batch=4), seed=4)
    other = copy.deepcopy(learner)
    obs = np.random.default_rng(4).normal(size=(4, 1, 2, 8)).astype(np.float32)
    sampled = [learner.act(row) for row in obs]
    rollout = dict(obs=obs, reward=np.ones((4, 1, 2), np.float32),
                   terminated=np.zeros((4, 1), bool), truncated=np.zeros((4, 1), bool),
                   next_value=np.zeros((4, 1, 2), np.float32),
                   **{key: np.stack([s[key] for s in sampled]) for key in ('raw', 'logprob', 'value')})
    altered = copy.deepcopy(rollout)
    altered['reward'][:, :, 1] *= np.arange(1, 5)[:, None] * 10
    torch.manual_seed(7)
    learner.update(rollout)
    torch.manual_seed(7)
    other.update(altered)
    assert learner.optimizers[0] is not learner.optimizers[1]
    assert not {id(p) for p in learner.policies[0].parameters()} & {id(p) for p in learner.policies[1].parameters()}
    for key, value in learner.policies[0].state_dict().items():
        torch.testing.assert_close(value, other.policies[0].state_dict()[key], rtol=0, atol=0)
    assert any(not torch.equal(value, other.policies[1].state_dict()[key])
               for key, value in learner.policies[1].state_dict().items())


def test_real_ippo_resume_and_frozen_evaluation(tmp_path):
    spec = ScenarioSpec('local_ippo', 'GRID33-K2',
                        (EventSpec('load', 'load_z', 11, .01, amplitude=1),),
                        TaskSpec(end_s=.04, confirmation_s=.01), integration_s=.0001)
    whole = train(spec, 'ippo_local', 9, tmp_path / 'whole', seed=11, rollout_steps=4, batch=2, hidden=(8,))
    first = train(spec, 'ippo_local', 5, tmp_path / 'first', preserve_rollout=True,
                  seed=11, rollout_steps=4, batch=2, hidden=(8,))
    assert first['pending_rollout_steps'] == 1
    resumed = train(spec, 'ippo_local', 4, tmp_path / 'resumed', resume=tmp_path / 'first/checkpoint.pt')
    assert whole['updates'] == resumed['updates']
    x = torch.load(tmp_path / 'whole/checkpoint.pt', weights_only=True)
    y = torch.load(tmp_path / 'resumed/checkpoint.pt', weights_only=True)
    equal(x['learner_state'], y['learner_state'])
    equal(x['runner_state'], y['runner_state'])
    assert x['metadata']['obs_dim'] == 8
    assert x['metadata']['reward_contract']['scope'].startswith('per_agent')
    result = evaluate(spec, FixedController(), tmp_path / 'evaluation',
                      checkpoint=tmp_path / 'whole/checkpoint.pt')
    assert result['controller'] == 'ippo_local'
    assert json.loads((tmp_path / 'evaluation/result.json').read_text())['end_s'] > 0
