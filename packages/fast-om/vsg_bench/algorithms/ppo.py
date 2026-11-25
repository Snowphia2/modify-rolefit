"""Independent local actors/values with team or per-agent rewards.

This is the declared Kang-style reimplementation architecture; it is not a
claim that the paper uniquely specified critic input or parameter sharing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .sac import mlp
from openmodelica_vsg.marl.mappo import compute_gae


@dataclass(frozen=True)
class PPOConfig:
    hidden: tuple[int, ...] = (256, 256, 256)
    learning_rate: float = 3e-4
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    epochs: int = 4
    batch: int = 128
    entropy: float = 0.


class LocalPolicy(nn.Module):
    def __init__(self, obs_dim: int, config: PPOConfig):
        super().__init__()
        self.actor = mlp(obs_dim, 2, config.hidden)
        self.value = mlp(obs_dim, 1, config.hidden)
        self.log_std = nn.Parameter(torch.full((2,), -1.))

    def evaluate(self, obs: torch.Tensor, raw: torch.Tensor | None = None, deterministic: bool = False):
        mean = self.actor(obs)
        distribution = Normal(mean, self.log_std.clamp(-5, 2).exp())
        raw = raw if raw is not None else mean if deterministic else distribution.sample()
        correction = 2*(np.log(2)-raw-nn.functional.softplus(-2*raw))
        logprob = (distribution.log_prob(raw)-correction).sum(dim=-1)
        return raw, logprob, self.value(obs).squeeze(-1), distribution.entropy().sum(dim=-1)


class IndependentPPO:
    def __init__(self, n_agents: int, obs_dim: int, config: PPOConfig = PPOConfig(), seed: int = 0):
        torch.manual_seed(seed)
        self.config = config
        self.obs_dim = obs_dim
        self.policies = nn.ModuleList([LocalPolicy(obs_dim, config) for _ in range(n_agents)])
        self.optimizers = [torch.optim.Adam(policy.parameters(), lr=config.learning_rate) for policy in self.policies]

    def training_state_dict(self) -> dict:
        return dict(version=1, config=asdict(self.config), obs_dim=self.obs_dim, n_agents=len(self.policies),
                    policies=self.policies.state_dict(), optimizers=[o.state_dict() for o in self.optimizers],
                    torch_rng=torch.get_rng_state().clone())

    def load_training_state_dict(self, state: dict) -> None:
        if (state.get("version") != 1 or state["config"] != asdict(self.config)
                or state["obs_dim"] != self.obs_dim or state["n_agents"] != len(self.policies)
                or len(state["optimizers"]) != len(self.optimizers)):
            raise ValueError("PPO training configuration or dimensions differ")
        self.policies.load_state_dict(state["policies"])
        for optimizer, saved in zip(self.optimizers, state["optimizers"], strict=True):
            optimizer.load_state_dict(saved)
        torch.set_rng_state(state["torch_rng"])

    def act(self, obs: np.ndarray, deterministic: bool = False) -> dict:
        if obs.ndim != 3 or obs.shape[1] != len(self.policies):
            raise ValueError("Expected local observations [env,agent,feature]")
        with torch.no_grad():
            values = [policy.evaluate(torch.as_tensor(obs[:, i], dtype=torch.float32), deterministic=deterministic)
                      for i, policy in enumerate(self.policies)]
        raw = np.stack([v[0].numpy() for v in values], axis=1)
        return dict(action=np.tanh(raw), raw=raw,
                    logprob=np.stack([v[1].numpy() for v in values], axis=1),
                    value=np.stack([v[2].numpy() for v in values], axis=1))

    def update(self, rollout: dict[str, np.ndarray]) -> dict:
        b = {k: torch.as_tensor(v) for k, v in rollout.items()}
        reports = []
        active = b.get("active_agents", torch.ones_like(b["value"], dtype=torch.bool))
        next_active = b.get("next_active_agents", active)
        rewards = b['reward']
        if rewards.shape not in (b['value'].shape, b['value'].shape[:-1]):
            raise ValueError('PPO rewards must have shape [time,env] or [time,env,agent]')
        if (active.shape != b["value"].shape or next_active.shape != active.shape
                or active.dtype != torch.bool or next_active.dtype != torch.bool):
            raise ValueError("PPO operating masks must be boolean [time,env,agent]")
        for i, (policy, optimizer) in enumerate(zip(self.policies, self.optimizers)):
            valid = active[..., i].flatten()
            if not valid.any():
                continue
            local_terminal = b["terminated"] | ~next_active[..., i]
            reward = rewards[..., i] if rewards.ndim == b['value'].ndim else rewards
            advantage, returns = compute_gae(reward, b["value"][..., i], b["next_value"][..., i],
                                             local_terminal, local_terminal | b["truncated"],
                                             self.config.gamma, self.config.gae_lambda)
            obs = b["obs"][..., i, :].reshape(-1, b["obs"].shape[-1]).float()
            raw = b["raw"][..., i, :].reshape(-1, 2).float()
            old = b["logprob"][..., i].flatten()
            advantage, returns = advantage.flatten(), returns.flatten()
            obs, raw, old = obs[valid], raw[valid], old[valid]
            advantage, returns = advantage[valid], returns[valid]
            advantage = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
            for _ in range(self.config.epochs):
                for ids in torch.randperm(len(obs)).split(self.config.batch):
                    _, logprob, value, entropy = policy.evaluate(obs[ids], raw[ids])
                    ratio = (logprob-old[ids]).exp()
                    surrogate = torch.minimum(ratio*advantage[ids],
                                              ratio.clamp(1-self.config.clip, 1+self.config.clip)*advantage[ids])
                    loss = -surrogate.mean()+.5*(value-returns[ids]).square().mean()-self.config.entropy*entropy.mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), .5)
                    optimizer.step()
                    reports.append(float(loss.detach()))
        return dict(mean_loss=float(np.mean(reports)) if reports else 0.,
                    operating_samples=int(active.sum()))
