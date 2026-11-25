"""Independent continuous SAC with separate actors, twin Qs and replay per VSG."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import json
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal


def mlp(input_dim: int, output_dim: int, hidden: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for size in hidden:
        layers.extend([nn.Linear(input_dim, size), nn.ReLU()])
        input_dim = size
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class SquashedActor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        self.action_dim = action_dim
        self.network = mlp(obs_dim, 2*action_dim, hidden)

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        mean, log_std = self.network(obs).chunk(2, dim=-1)
        distribution = Normal(mean, log_std.clamp(-5, 2).exp())
        raw = mean if deterministic else distribution.rsample()
        action = raw.tanh()
        # Stable tanh Jacobian without inverse-tanh at action bounds.
        correction = 2*(np.log(2)-raw-nn.functional.softplus(-2*raw))
        logprob = (distribution.log_prob(raw)-correction).sum(dim=-1)
        return action, logprob


class Replay:
    def __init__(self, capacity: int, obs_dim: int, action_dim: int, seed: int):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity, self.position, self.size = capacity, 0, 0
        self.rng = np.random.default_rng(seed)
        self.data = dict(obs=np.empty((capacity, obs_dim), np.float32),
                         next_obs=np.empty((capacity, obs_dim), np.float32),
                         action=np.empty((capacity, action_dim), np.float32),
                         reward=np.empty(capacity, np.float32),
                         terminated=np.empty(capacity, bool))

    def add(self, obs, action, reward, next_obs, terminated) -> None:
        transition = dict(obs=obs, action=action, reward=reward, next_obs=next_obs, terminated=terminated)
        converted = {}
        for key, value in transition.items():
            array = np.asarray(value)
            if array.shape != self.data[key].shape[1:] or not np.isfinite(array).all():
                raise ValueError("Invalid transition must not enter replay")
            with np.errstate(over="ignore", invalid="ignore"):
                converted[key] = array.astype(self.data[key].dtype)
            if not np.isfinite(converted[key]).all():
                raise ValueError("Transition exceeds replay storage precision")
        if not isinstance(terminated, (bool, np.bool_)):
            raise ValueError("Replay termination must be boolean")
        for key, value in converted.items():
            self.data[key][self.position] = value
        self.position = (self.position+1) % self.capacity
        self.size = min(self.capacity, self.size+1)

    def sample(self, batch: int) -> dict[str, torch.Tensor]:
        if not isinstance(batch, int) or batch < 1:
            raise ValueError("Replay batch must be a positive integer")
        if self.size < batch:
            raise ValueError("Insufficient replay for requested batch")
        ids = self.rng.choice(self.size, size=batch, replace=False)
        return {key: torch.from_numpy(value[ids]) for key, value in self.data.items()}

    def state_dict(self) -> dict:
        return dict(version=1, capacity=self.capacity, position=self.position, size=self.size,
                    rng_json=json.dumps(self.rng.bit_generator.state, sort_keys=True),
                    data={k: torch.from_numpy(v[:self.size].copy()) for k, v in self.data.items()})

    def load_state_dict(self, state: dict) -> None:
        if state.get("version") != 1 or state["capacity"] != self.capacity:
            raise ValueError("Replay version/capacity differs")
        size, position = state["size"], state["position"]
        if (type(size) is not int or type(position) is not int or not 0 <= size <= self.capacity
                or not 0 <= position < self.capacity or (size < self.capacity and position != size)):
            raise ValueError("Replay size/position is invalid")
        if set(state["data"]) != set(self.data):
            raise ValueError("Replay fields differ")
        checked = {}
        for key, destination in self.data.items():
            value = state["data"][key]
            expected = (size, *destination.shape[1:])
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected:
                raise ValueError("Replay checkpoint shape differs")
            array = value.detach().cpu().numpy()
            if array.dtype != destination.dtype or not np.isfinite(array).all():
                raise ValueError("Replay checkpoint dtype or finite values differ")
            checked[key] = array.copy()
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(state["rng_json"])
        # Validation precedes mutation, so invalid checkpoints do not corrupt
        # an already populated replay buffer.
        for key, array in checked.items():
            self.data[key][:size] = array
        self.size, self.position, self.rng = size, position, rng


@dataclass(frozen=True)
class SACConfig:
    hidden: tuple[int, ...] = (128, 128, 128, 128)
    learning_rate: float = 3e-4
    gamma: float = .99
    tau: float = .005
    initial_alpha: float = .2
    batch: int = 128
    capacity: int = 100000


class SACAgent:
    def __init__(self, obs_dim: int, action_dim: int = 2, config: SACConfig = SACConfig(), seed: int = 0):
        if not 0 < config.gamma <= 1 or not 0 < config.tau <= 1 or config.initial_alpha <= 0:
            raise ValueError("Invalid SAC configuration")
        self.config = config
        self.actor = SquashedActor(obs_dim, action_dim, config.hidden)
        self.critics = nn.ModuleList([mlp(obs_dim+action_dim, 1, config.hidden) for _ in range(2)])
        self.targets = copy.deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=config.learning_rate)
        self.log_alpha = nn.Parameter(torch.tensor(float(np.log(config.initial_alpha)), dtype=torch.float32))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.learning_rate)
        self.target_entropy = -float(action_dim)
        self.replay = Replay(config.capacity, obs_dim, action_dim, seed)

    def state_dict(self, include_replay: bool = True) -> dict:
        state = dict(actor=self.actor.state_dict(), critics=self.critics.state_dict(),
                     targets=self.targets.state_dict(), log_alpha=self.log_alpha.detach().clone(),
                     actor_optimizer=self.actor_optimizer.state_dict(),
                     critic_optimizer=self.critic_optimizer.state_dict(),
                     alpha_optimizer=self.alpha_optimizer.state_dict())
        if include_replay:
            state["replay"] = self.replay.state_dict()
        return state

    def load_state_dict(self, state: dict, require_replay: bool = True) -> None:
        if require_replay and "replay" not in state:
            raise ValueError("SAC training restoration requires saved replay")
        if "replay" in state:
            self.replay.load_state_dict(state["replay"])
        self.actor.load_state_dict(state["actor"])
        self.critics.load_state_dict(state["critics"])
        self.targets.load_state_dict(state["targets"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])

    def update(self) -> dict:
        b = self.replay.sample(self.config.batch)
        with torch.no_grad():
            next_action, next_logprob = self.actor.sample(b["next_obs"])
            next_input = torch.cat([b["next_obs"], next_action], dim=-1)
            target_q = torch.stack([q(next_input).squeeze(-1) for q in self.targets]).min(dim=0).values
            target = b["reward"]+self.config.gamma*(~b["terminated"])*(target_q-self.log_alpha.exp()*next_logprob)
        current_input = torch.cat([b["obs"], b["action"]], dim=-1)
        critic_loss = sum(nn.functional.mse_loss(q(current_input).squeeze(-1), target) for q in self.critics)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        self.critics.requires_grad_(False)
        action, logprob = self.actor.sample(b["obs"])
        qs = torch.stack([q(torch.cat([b["obs"], action], dim=-1)).squeeze(-1) for q in self.critics]).min(dim=0).values
        actor_loss = (self.log_alpha.exp().detach()*logprob-qs).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        self.critics.requires_grad_(True)
        alpha_loss = -(self.log_alpha*(logprob.detach()+self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            for source, target_parameter in zip(self.critics.parameters(), self.targets.parameters()):
                target_parameter.lerp_(source, self.config.tau)
        return dict(critic_loss=float(critic_loss.detach()), actor_loss=float(actor_loss.detach()),
                    alpha=float(self.log_alpha.exp().detach()))


class IndependentSAC:
    def __init__(self, n_agents: int, obs_dim: int, config: SACConfig = SACConfig(), seed: int = 0):
        torch.manual_seed(seed)
        self.config = config
        self.obs_dim = obs_dim
        self.agents = [SACAgent(obs_dim, config=config, seed=seed+i) for i in range(n_agents)]

    def training_state_dict(self) -> dict:
        return dict(version=1, config=asdict(self.config), n_agents=len(self.agents), obs_dim=self.obs_dim,
                    torch_rng=torch.get_rng_state().clone(), agents=[a.state_dict() for a in self.agents])

    def load_training_state_dict(self, state: dict) -> None:
        if (state.get("version") != 1 or state["config"] != asdict(self.config)
                or state["n_agents"] != len(self.agents) or state["obs_dim"] != self.obs_dim):
            raise ValueError("SAC training configuration/dimensions differ")
        if len(state["agents"]) != len(self.agents):
            raise ValueError("SAC checkpoint agent count differs")
        for agent, saved in zip(self.agents, state["agents"], strict=True):
            agent.load_state_dict(saved)
        torch.set_rng_state(state["torch_rng"])

    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        if observation.ndim != 3 or observation.shape[1] != len(self.agents):
            raise ValueError("Expected observations [environment, agent, feature]")
        with torch.no_grad():
            return np.stack([agent.actor.sample(torch.as_tensor(observation[:, i], dtype=torch.float32), deterministic)[0].numpy()
                             for i, agent in enumerate(self.agents)], axis=1)
