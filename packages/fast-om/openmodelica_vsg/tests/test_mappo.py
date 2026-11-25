"""Numerical and optimization checks for the MAPPO implementation."""

import math

import pytest
import torch

from openmodelica_vsg.marl.mappo import (
    MAPPOPolicy,
    MAPPORollout,
    PPOConfig,
    compute_gae,
)


def test_gae_bootstraps_truncation_without_crossing_reset() -> None:
    # The second episode's reward must not enter the first episode's GAE.
    rewards = torch.tensor([[1.0], [2.0], [100.0]])
    values = torch.tensor([[10.0], [20.0], [30.0]])
    next_values = torch.tensor([[20.0], [50.0], [0.0]])
    terminated = torch.tensor([[False], [False], [True]])
    episode_done = torch.tensor([[False], [True], [True]])
    advantages, returns = compute_gae(
        rewards, values, next_values, terminated, episode_done, 0.9, 1.0
    )
    # t=1 is a time limit: 2 + .9*50 - 20 = 27.
    # t=0 propagates within the same episode: 1 + .9*20 - 10 + .9*27 = 33.3.
    torch.testing.assert_close(advantages[:, 0], torch.tensor([33.3, 27.0, 70.0]))
    torch.testing.assert_close(returns[:, 0], torch.tensor([43.3, 47.0, 100.0]))


def test_gae_true_termination_suppresses_bootstrap() -> None:
    advantages, returns = compute_gae(
        rewards=torch.tensor([[2.0]]),
        values=torch.tensor([[3.0]]),
        next_values=torch.tensor([[1000.0]]),
        terminated=torch.tensor([[True]]),
        episode_done=torch.tensor([[True]]),
        gamma=0.99,
        gae_lambda=0.95,
    )
    torch.testing.assert_close(advantages, torch.tensor([[-1.0]]))
    torch.testing.assert_close(returns, torch.tensor([[2.0]]))


def test_act_logprob_matches_evaluate_and_tanh_change_of_variables() -> None:
    torch.manual_seed(1)
    policy = MAPPOPolicy(obs_dim=4, state_dim=7, n_agents=10)
    observations = torch.randn(3, 10, 4)
    states = torch.randn(3, 7)
    actions, raw_actions, old_logprobs, old_values = policy.act(observations, states)
    logprobs, entropy, values = policy.evaluate(observations, states, raw_actions)

    assert actions.shape == (3, 10, 2)
    assert torch.all(actions.abs() < 1.0)
    torch.testing.assert_close(actions, raw_actions.tanh())
    torch.testing.assert_close(logprobs, old_logprobs)
    torch.testing.assert_close(values, old_values)
    assert entropy.shape == (3, 10)
    assert torch.isfinite(entropy).all()

    # Independent change-of-variables calculation for the first agent.
    mean = policy.actor(observations)[0, 0]
    std = policy.log_std.exp()
    normal = torch.distributions.Normal(mean, std)
    sample = raw_actions[0, 0]
    reference = (normal.log_prob(sample) - torch.log1p(-sample.tanh().square())).sum()
    torch.testing.assert_close(logprobs[0, 0], reference)


def test_update_changes_actor_and_team_critic_parameters() -> None:
    torch.manual_seed(2)
    policy = MAPPOPolicy(obs_dim=5, state_dim=6)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-3)
    t, n = 5, 4
    observations = torch.randn(t, n, 10, 5)
    states = torch.randn(t, n, 6)
    with torch.no_grad():
        actions, raw_actions, logprobs, values = policy.act(
            observations.flatten(0, 1), states.flatten(0, 1)
        )
        next_values = policy.value(torch.randn(t, n, 6))
    assert actions.shape == (t * n, 10, 2)
    rollout = MAPPORollout(
        observations=observations,
        states=states,
        raw_actions=raw_actions.reshape(t, n, 10, 2),
        logprobs=logprobs.reshape(t, n, 10),
        values=values.reshape(t, n),
        rewards=torch.randn(t, n) + 0.5,
        next_values=next_values,
        terminated=torch.zeros(t, n, dtype=torch.bool),
        truncated=torch.zeros(t, n, dtype=torch.bool),
    )
    actor_before = policy.actor[0].weight.detach().clone()
    critic_before = policy.critic[0].weight.detach().clone()
    logs = policy.update(
        rollout, optimizer,
        PPOConfig(epochs=2, minibatch_size=8, gamma=0.995, entropy_coef=0.01),
    )
    assert not torch.equal(policy.actor[0].weight, actor_before)
    assert not torch.equal(policy.critic[0].weight, critic_before)
    assert logs["updates"] == 6.0
    assert all(math.isfinite(value) for value in logs.values())


def test_shape_checks_reject_wrong_agent_count() -> None:
    policy = MAPPOPolicy(obs_dim=4, state_dim=6)
    with pytest.raises(ValueError, match="observations"):
        policy.act(torch.zeros(2, 9, 4), torch.zeros(2, 6))
