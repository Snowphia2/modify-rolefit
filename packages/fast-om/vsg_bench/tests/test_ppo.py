import numpy as np
import torch
import copy

from vsg_bench.algorithms.ppo import IndependentPPO, PPOConfig


def test_ppo_updates_independent_policies_and_keeps_raw_action_likelihood():
    algorithm = IndependentPPO(2, 3, PPOConfig(hidden=(16, 16), epochs=1, batch=4), seed=7)
    rng = np.random.default_rng(7)
    observations = rng.normal(size=(4, 1, 2, 3)).astype(np.float32)
    sampled = [algorithm.act(obs) for obs in observations]
    original = [p.detach().clone() for p in algorithm.policies[0].parameters()]
    buffer = dict(obs=observations, reward=np.ones((4, 1), np.float32),
                  terminated=np.array([[False], [False], [False], [True]]),
                  truncated=np.zeros((4, 1), bool),
                  **{k: np.stack([v[k] for v in sampled]) for k in ("raw", "logprob", "value")},
                  next_value=np.zeros((4, 1, 2), np.float32))
    report = algorithm.update(buffer)
    assert np.isfinite(report["mean_loss"])
    assert any(not torch.equal(a, b) for a, b in zip(original, algorithm.policies[0].parameters()))
    assert algorithm.policies[0].actor is not algorithm.policies[1].actor


def test_retirement_cuts_bootstrap_and_excludes_inactive_policy_updates():
    algorithm = IndependentPPO(2, 3, PPOConfig(hidden=(8,), epochs=1, batch=4), seed=4)
    control = copy.deepcopy(algorithm)
    observations = np.ones((3, 1, 2, 3), np.float32)
    sampled = [algorithm.act(obs) for obs in observations]
    active = np.zeros((3, 1, 2), bool)
    active[0, 0, 0] = True
    buffer = dict(obs=observations, reward=np.ones((3, 1), np.float32),
                  terminated=np.zeros((3, 1), bool), truncated=np.zeros((3, 1), bool),
                  active_agents=active, next_active_agents=np.zeros_like(active),
                  **{k: np.stack([v[k] for v in sampled]) for k in ("raw", "logprob", "value")},
                  next_value=np.full((3, 1, 2), 1e6, np.float32))
    inactive_before = copy.deepcopy(algorithm.policies[1].state_dict())
    report = algorithm.update(buffer)
    buffer["next_value"][:] = 0.
    control.update(buffer)
    assert report["operating_samples"] == 1
    for key, value in algorithm.policies[1].state_dict().items():
        torch.testing.assert_close(value, inactive_before[key], rtol=0, atol=0)
    for key, value in algorithm.policies[0].state_dict().items():
        torch.testing.assert_close(value, control.policies[0].state_dict()[key], rtol=0, atol=0)
