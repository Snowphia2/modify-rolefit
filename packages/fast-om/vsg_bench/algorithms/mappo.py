"""Benchmark MAPPO operating-source masks; original repository policy is preserved.

Team GAE/value learning continues through individual source retirement. Actor
loss, entropy, KL and clipping diagnostics exclude retired sources and average
first over operating sources, then over team transitions. All-active behavior
delegates to the original policy for checkpoint and update compatibility.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor, nn
from openmodelica_vsg.marl.mappo import (
    MAPPOPolicy as OriginalMAPPOPolicy, MAPPORollout as OriginalRollout,
    PPOConfig, compute_gae,
)

@dataclass(frozen=True)
class MAPPORollout(OriginalRollout):
    active_agents: Tensor | None = None
    operating_sources: Tensor | None = None

class MAPPOPolicy(OriginalMAPPOPolicy):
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

        active = rollout.active_agents
        if active is None:
            return super().update(rollout, optimizer, config)
        if active.shape != (t, n, agents) or active.dtype != torch.bool:
            raise ValueError("Operating mask must be boolean [T,N,A]")
        if not active.any(dim=-1).all():
            sources = rollout.operating_sources
            if (sources is None or sources.dtype != torch.bool or sources.ndim != 3
                    or sources.shape[:2] != (t, n) or not sources.any(dim=-1).all()):
                raise ValueError("Each team transition must retain an operating source")
        if active.all():
            return super().update(rollout, optimizer, config)
        device = next(self.parameters()).device
        def on_device(tensor: Tensor) -> Tensor:
            return tensor.detach().to(device)

        active = on_device(active).reshape(t*n, agents)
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
                operating = active[mb]
                if operating.any():
                    logprobs, entropy, new_values = self.evaluate(
                        observations[mb], states[mb], raw_actions[mb]
                    )
                else:
                    # No actor graph: Adam must not move retired actors using
                    # momentum from older active samples during critic-only steps.
                    logprobs = old_logprobs[mb]
                    entropy = torch.zeros_like(logprobs)
                    new_values = self.critic(states[mb]).squeeze(-1)
                def operating_mean(x: Tensor) -> Tensor:
                    # Each environment transition retains equal weight when the
                    # number of connected sources changes.
                    return torch.where(operating, x, 0.).sum(dim=-1).div(operating.sum(dim=-1).clamp_min(1)).mean()
                logratio = torch.where(operating, logprobs - old_logprobs[mb], 0.)
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = operating_mean((ratio - 1.0) - logratio)
                    clip_fraction = operating_mean(((ratio - 1.0).abs() > config.clip_coef).float())
                if config.target_kl is not None and approx_kl > config.target_kl:
                    stopped_early = True
                    break
                actor_advantages = advantages[mb, None]
                pg_loss = -operating_mean(torch.minimum(
                    ratio * actor_advantages,
                    ratio.clamp(1.0 - config.clip_coef, 1.0 + config.clip_coef)
                    * actor_advantages,
                ))
                value_loss = 0.5 * (new_values - returns[mb]).square().mean()
                mean_entropy = operating_mean(entropy)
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
