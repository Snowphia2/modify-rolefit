"""Shared actor and centralized team critic for continuous-action MAPPO.

The caller supplies an agent identity as part of each local observation.  A
rollout contains one team reward and one value per environment transition.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.distributions import Normal


LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    terminated: Tensor,
    episode_done: Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[Tensor, Tensor]:
    """Return team advantages and returns, each shaped ``[T, N]``.

    ``next_values[t]`` is evaluated at the actual successor of step ``t``.
    At a time limit, this must be the final observation before reset.  A true
    termination suppresses that bootstrap.  Either kind of episode boundary
    stops the recursive advantage from reaching the next episode.
    """
    shape = rewards.shape
    if rewards.ndim != 2 or any(
        tensor.shape != shape
        for tensor in (values, next_values, terminated, episode_done)
    ):
        raise ValueError("GAE inputs must all have shape [T, N]")
    if not 0.0 <= gamma <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gamma and gae_lambda must be in [0, 1]")

    advantages = torch.empty_like(rewards)
    gae = torch.zeros_like(rewards[0])
    for step in reversed(range(shape[0])):
        bootstrap = (~terminated[step].bool()).to(rewards.dtype)
        continue_episode = (~episode_done[step].bool()).to(rewards.dtype)
        delta = rewards[step] + gamma * bootstrap * next_values[step] - values[step]
        gae = delta + gamma * gae_lambda * continue_episode * gae
        advantages[step] = gae
    return advantages, advantages + values


@dataclass(frozen=True)
class MAPPORollout:
    """On-policy rollout, with leading dimensions ``[time, environments]``.

    ``observations``: [T,N,A,O]; ``states``: [T,N,S]; ``raw_actions``:
    [T,N,A,2]; ``logprobs``: [T,N,A].  The remaining tensors have [T,N].
    ``next_values`` is evaluated on each transition's pre-reset successor.
    ``truncated`` marks a time limit; ``terminated`` marks an absorbing end.
    """

    observations: Tensor
    states: Tensor
    raw_actions: Tensor
    logprobs: Tensor
    values: Tensor
    rewards: Tensor
    next_values: Tensor
    terminated: Tensor
    truncated: Tensor


@dataclass(frozen=True)
class PPOConfig:
    epochs: int = 4
    minibatch_size: int = 256  # Number of environment transitions, not agents.
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float | None = None
    normalize_advantages: bool = True


class MAPPOPolicy(nn.Module):
    """One parameter-shared actor for all agents and one team-value critic."""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_agents: int = 10,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if min(obs_dim, state_dim, n_agents, hidden_dim) <= 0:
            raise ValueError("All network dimensions must be positive")
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.n_agents = n_agents
        self.actor = self._mlp(obs_dim, hidden_dim, 2)
        self.critic = self._mlp(state_dim, hidden_dim, 1)
        self.log_std = nn.Parameter(torch.full((2,), -0.7))

    @staticmethod
    def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
        layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )
        for layer in layers:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=2**0.5)
                nn.init.constant_(layer.bias, 0.0)
        nn.init.orthogonal_(layers[-1].weight, gain=0.01)
        return layers

    def _check_inputs(self, observations: Tensor, states: Tensor) -> None:
        if observations.ndim != 3 or observations.shape[-2:] != (
            self.n_agents,
            self.obs_dim,
        ):
            raise ValueError("observations must have shape [N, n_agents, obs_dim]")
        if states.shape != (observations.shape[0], self.state_dim):
            raise ValueError("states must have shape [N, state_dim]")

    def _distribution(self, observations: Tensor) -> Normal:
        mean = self.actor(observations)
        std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
        return Normal(mean, std)

    @staticmethod
    def _logprob(distribution: Normal, raw_actions: Tensor) -> Tensor:
        # Stable log(1 - tanh(x)^2), following the tanh-Gaussian transform.
        log_jacobian = 2.0 * (
            math.log(2.0)
            - raw_actions
            - torch.nn.functional.softplus(-2.0 * raw_actions)
        )
        return (distribution.log_prob(raw_actions) - log_jacobian).sum(dim=-1)

    @torch.no_grad()
    def act(
        self, observations: Tensor, states: Tensor, deterministic: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return tanh actions, raw actions, corrected log probabilities, team values."""
        self._check_inputs(observations, states)
        distribution = self._distribution(observations)
        raw_actions = distribution.mean if deterministic else distribution.sample()
        actions = raw_actions.tanh()
        return (
            actions,
            raw_actions,
            self._logprob(distribution, raw_actions),
            self.critic(states).squeeze(-1),
        )

    def evaluate(
        self, observations: Tensor, states: Tensor, raw_actions: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Recompute corrected log probabilities, sampled entropy, team values."""
        self._check_inputs(observations, states)
        if raw_actions.shape != (*observations.shape[:2], 2):
            raise ValueError("raw_actions must have shape [N, n_agents, 2]")
        distribution = self._distribution(observations)
        logprobs = self._logprob(distribution, raw_actions)
        # A fresh reparameterized action estimates entropy of the squashed policy.
        entropy = -self._logprob(distribution, distribution.rsample())
        return logprobs, entropy, self.critic(states).squeeze(-1)

    @torch.no_grad()
    def value(self, states: Tensor) -> Tensor:
        """Evaluate one centralized team value per global state."""
        if states.shape[-1] != self.state_dim:
            raise ValueError("states must end with state_dim")
        return self.critic(states).squeeze(-1)

    def update(
        self,
        rollout: MAPPORollout,
        optimizer: torch.optim.Optimizer,
        config: PPOConfig = PPOConfig(),
    ) -> dict[str, float]:
        """Run PPO epochs over an on-policy rollout and return mean diagnostics."""
        if config.epochs <= 0 or config.minibatch_size <= 0:
            raise ValueError("epochs and minibatch_size must be positive")
        t, n, agents, obs_dim = rollout.observations.shape
        expected_team = (t, n)
        if (agents, obs_dim) != (self.n_agents, self.obs_dim):
            raise ValueError("Rollout observations do not match policy dimensions")
        if rollout.states.shape != (t, n, self.state_dim):
            raise ValueError("Rollout states have incorrect shape")
        if rollout.raw_actions.shape != (t, n, agents, 2) or rollout.logprobs.shape != (
            t, n, agents
        ):
            raise ValueError("Rollout action tensors have incorrect shape")
        if any(
            tensor.shape != expected_team
            for tensor in (
                rollout.values,
                rollout.rewards,
                rollout.next_values,
                rollout.terminated,
                rollout.truncated,
            )
        ):
            raise ValueError("Rollout team tensors must have shape [T, N]")

        device = next(self.parameters()).device
        def on_device(tensor: Tensor) -> Tensor:
            return tensor.detach().to(device)

        observations = on_device(rollout.observations).reshape(t * n, agents, obs_dim)
        states = on_device(rollout.states).reshape(t * n, self.state_dim)
        raw_actions = on_device(rollout.raw_actions).reshape(t * n, agents, 2)
        old_logprobs = on_device(rollout.logprobs).reshape(t * n, agents)
        values = on_device(rollout.values)
        rewards = on_device(rollout.rewards)
        next_values = on_device(rollout.next_values)
        terminated = on_device(rollout.terminated).bool()
        truncated = on_device(rollout.truncated).bool()
        if torch.any(terminated & truncated):
            raise ValueError("A step cannot be both terminated and truncated")
        advantages, returns = compute_gae(
            rewards, values, next_values, terminated, terminated | truncated,
            config.gamma, config.gae_lambda,
        )
        advantages = advantages.flatten()
        returns = returns.flatten()
        if config.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (
                advantages.std(unbiased=False) + 1e-8
            )

        totals = {key: 0.0 for key in (
            "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"
        )}
        updates = 0
        stopped_early = False
        for _ in range(config.epochs):
            indices = torch.randperm(t * n, device=device)
            for start in range(0, t * n, config.minibatch_size):
                mb = indices[start:start + config.minibatch_size]
                logprobs, entropy, new_values = self.evaluate(
                    observations[mb], states[mb], raw_actions[mb]
                )
                logratio = logprobs - old_logprobs[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > config.clip_coef).float().mean()
                if config.target_kl is not None and approx_kl > config.target_kl:
                    stopped_early = True
                    break
                actor_advantages = advantages[mb, None]
                pg_loss = -torch.minimum(
                    ratio * actor_advantages,
                    ratio.clamp(1.0 - config.clip_coef, 1.0 + config.clip_coef)
                    * actor_advantages,
                ).mean()
                value_loss = 0.5 * (new_values - returns[mb]).square().mean()
                mean_entropy = entropy.mean()
                loss = pg_loss + config.value_coef * value_loss - config.entropy_coef * mean_entropy
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), config.max_grad_norm)
                optimizer.step()
                for key, metric in (
                    ("policy_loss", pg_loss), ("value_loss", value_loss),
                    ("entropy", mean_entropy), ("approx_kl", approx_kl),
                    ("clip_fraction", clip_fraction),
                ):
                    totals[key] += float(metric.detach())
                updates += 1
            if stopped_early:
                break
        if updates == 0:
            # target_kl may reject the first minibatch after a stale rollout.
            return {**totals, "updates": 0.0, "early_stop": float(stopped_early)}
        return {
            **{key: value / updates for key, value in totals.items()},
            "updates": float(updates),
            "early_stop": float(stopped_early),
        }
