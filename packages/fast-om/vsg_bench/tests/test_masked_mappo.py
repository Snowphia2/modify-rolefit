import copy
from dataclasses import replace
import numpy as np
import pytest
import torch
from vsg_bench.algorithms.mappo import MAPPOPolicy, MAPPORollout, PPOConfig
from vsg_bench.features import kang_reward, yang_reward


def rollout(policy):
    torch.manual_seed(7)
    obs = torch.randn(4, 1, 3, 5)
    states = torch.randn(4, 1, 6)
    sampled = [policy.act(o, s) for o, s in zip(obs, states)]
    return MAPPORollout(obs, states, torch.stack([x[1] for x in sampled]),
                       torch.stack([x[2] for x in sampled]), torch.stack([x[3] for x in sampled]),
                       torch.arange(4.).reshape(4, 1), torch.zeros(4, 1),
                       torch.tensor([[False], [False], [False], [True]]), torch.zeros(4, 1, dtype=torch.bool))


def update(policy, data):
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    torch.manual_seed(17)
    return policy.update(data, optimizer, PPOConfig(epochs=1, minibatch_size=4, entropy_coef=.01))


def test_all_active_mask_preserves_original_update_exactly():
    policy = MAPPOPolicy(5, 6, 3, 8)
    other = copy.deepcopy(policy)
    data = rollout(policy)
    a = update(policy, data)
    b = update(other, replace(data, active_agents=torch.ones(4, 1, 3, dtype=torch.bool)))
    assert a == b
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(value, other.state_dict()[key], rtol=0, atol=0)


def test_retired_action_likelihood_cannot_change_update_or_kl_gate():
    policy = MAPPOPolicy(5, 6, 3, 8)
    other = copy.deepcopy(policy)
    mask = torch.ones(4, 1, 3, dtype=torch.bool)
    mask[1:, :, 0] = False
    data = replace(rollout(policy), active_agents=mask)
    changed_raw, changed_log = data.raw_actions.clone(), data.logprobs.clone()
    changed_raw[~mask] = 1e6
    changed_log[~mask] = -1e9
    a = update(policy, data)
    b = update(other, replace(data, raw_actions=changed_raw, logprobs=changed_log))
    assert a == b
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(value, other.state_dict()[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="operating source"):
        update(other, replace(data, active_agents=torch.zeros_like(mask)))


def test_retired_frequency_and_parameters_cannot_change_tracking_rewards():
    live = np.array([[True, False, True]])
    obs = np.zeros((1, 3, 3))
    obs[..., 0] = 60.
    omega = np.array([[.1, 0., -.1]])
    offsets = np.ones((1, 3, 2))
    adjacency = np.ones((3, 3))
    before_kang = kang_reward(obs, active_agents=live)
    before_yang = yang_reward(omega, adjacency, offsets, live)
    obs[:, 1, :2] = 1e6
    omega[:, 1] = 1e6
    offsets[:, 1] = 1e6
    np.testing.assert_array_equal(kang_reward(obs, active_agents=live), before_kang)
    np.testing.assert_array_equal(yang_reward(omega, adjacency, offsets, live), before_yang)
    assert before_yang[0, 1] == 0.


def test_external_source_keeps_team_alive_with_no_actor_samples_or_momentum_updates():
    policy=MAPPOPolicy(5,6,3,8)
    optimizer=torch.optim.Adam(policy.parameters(),lr=3e-4)
    data=rollout(policy)
    policy.update(data,optimizer,PPOConfig(epochs=1,minibatch_size=4))
    before=copy.deepcopy(policy.actor.state_dict())
    log_std=policy.log_std.detach().clone()
    retired=replace(rollout(policy),active_agents=torch.zeros(4,1,3,dtype=torch.bool),
                    operating_sources=torch.ones(4,1,1,dtype=torch.bool))
    report=policy.update(retired,optimizer,PPOConfig(epochs=1,minibatch_size=4,entropy_coef=.1))
    assert report['policy_loss']==0 and report['entropy']==0 and report['approx_kl']==0
    for key,value in policy.actor.state_dict().items():
        torch.testing.assert_close(value,before[key],rtol=0,atol=0)
    torch.testing.assert_close(policy.log_std,log_std,rtol=0,atol=0)
