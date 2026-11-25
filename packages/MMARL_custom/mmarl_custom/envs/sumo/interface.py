"""不经过同构 PettingZoo 包装，统一语义槽位与无效相位掩码。"""

from typing import Any, cast
from pathlib import Path
import os

import gymnasium as gym
import numpy as np
from sumo_rl import DefaultObservationFunction, SumoEnvironment

from mmarl.framework.envs.sumo.harl.sumo_interface import SumoEnvInterface
from mmarl.framework.envs.sumo.mmarl.config import SumoEnvConfig
from .rewards import aggregate_rewards
from .simulation import ObservableSumoEnvironment


class HeterogeneousSumoEnv:
    """actor: phase/min-green/density/queue/lane-mask/ID；critic: 所有 actor 观测。"""

    def __init__(self, cfg: SumoEnvConfig):
        self.decentralized = getattr(cfg, 'decentralized', False)
        args = cfg.to_harl_env_args()
        args.pop('state_type', None)
        args['observation_class'] = DefaultObservationFunction
        self.root = ObservableSumoEnvironment(**args)
        self.agents = list(self.root.ts_ids)
        self.n_agents = len(self.agents)
        self.phase_count = [self.root.traffic_signals[a].num_green_phases for a in self.agents]
        self.lane_count = [len(self.root.traffic_signals[a].lanes) for a in self.agents]
        self.max_phases, self.max_lanes = max(self.phase_count), max(self.lane_count)
        self.obs_dim = self.max_phases + 1 + 3 * self.max_lanes + self.n_agents
        box = gym.spaces.Box(0, 1, shape=(self.obs_dim,), dtype=np.float32)
        self.observation_space = [box] * self.n_agents
        self.action_space = [gym.spaces.Discrete(self.max_phases)] * self.n_agents
        self.share_observation_space = [gym.spaces.Box(
            0, 1, shape=(self.obs_dim if self.decentralized else self.obs_dim * self.n_agents,), dtype=np.float32,
        )] * self.n_agents
        self._seed = 0
        self.cur_step = 0
        self.max_cycles = cfg.max_cycles
        self.trajectory_dir = getattr(cfg, 'trajectory_dir', None)
        self._trajectory: dict[str, list] = {}
        self.episode = 0

    def seed(self, seed: int) -> None:
        self._seed = seed

    def available(self) -> list[np.ndarray]:
        return [(np.arange(self.max_phases) < n).astype(np.float32) for n in self.phase_count]

    def encode(self, raw: dict[str, np.ndarray]) -> list[np.ndarray]:
        encoded = []
        for index, name in enumerate(self.agents):
            phase, lanes = self.phase_count[index], self.lane_count[index]
            obs = raw[name]
            phase_values = np.pad(obs[:phase], (0, self.max_phases - phase))
            density = np.pad(obs[phase + 1:phase + 1 + lanes], (0, self.max_lanes - lanes))
            queue = np.pad(obs[phase + 1 + lanes:], (0, self.max_lanes - lanes))
            lane_mask = (np.arange(self.max_lanes) < lanes).astype(np.float32)
            identity = np.eye(self.n_agents, dtype=np.float32)[index]
            encoded.append(np.concatenate([
                phase_values, obs[phase:phase + 1], density, queue, lane_mask, identity,
            ]).astype(np.float32))
        return encoded

    def pack(self, raw: dict[str, np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        obs = self.encode(raw)
        if self.decentralized:
            return obs, [value.copy() for value in obs], self.available()
        state = np.concatenate(obs)
        return obs, [state] * self.n_agents, self.available()

    def reset(self) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        self.cur_step = 0
        result = self.pack(self.root.reset(seed=self._seed))
        self.episode += 1
        self._trajectory = {'observations': [np.stack(result[0])], 'actions': [],
                            'queued': [self.queues()], 'times': [self.root.sim_step]}
        return result

    def queues(self) -> np.ndarray:
        return np.asarray([self.root.traffic_signals[a].get_total_queued() for a in self.agents], dtype=np.float32)

    def step(self, actions: list[int]) -> tuple:
        for identity, action, count in zip(self.agents, actions, self.phase_count, strict=True):
            if action < 0 or action >= count:
                raise ValueError(
                    f'Policy selected an invalid intersection phase: agent={identity}, '
                    f'action={action}, valid=[0,{count}), seed={self._seed}, '
                    f'episode={self.episode}, step={self.cur_step}, time={self.root.sim_step}'
                )
        raw, native_rewards, done, info = self.root.step(dict(zip(self.agents, actions, strict=True)))
        self.cur_step += 1
        obs, state, available = self.pack(raw)
        queued = self.queues()
        finished = bool(done['__all__']) or self.cur_step >= self.max_cycles
        infos = [dict(info, bad_transition=finished, curr_step=self.cur_step) for _ in self.agents]
        if self.trajectory_dir is not None:
            self._trajectory['observations'].append(np.stack(obs))
            self._trajectory['actions'].append(np.asarray(actions, dtype=np.int64))
            self._trajectory['queued'].append(queued)
            self._trajectory['times'].append(self.root.sim_step)
            if finished:
                folder = Path(self.trajectory_dir)
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    folder / f'worker{os.getpid()}_seed{self._seed}_episode{self.episode}.npz',
                    **{key: np.asarray(value) for key, value in self._trajectory.items()},
                    agents=np.asarray(self.agents), seed=self._seed,
                )
        rewards = aggregate_rewards(native_rewards, self.agents, self.decentralized)
        return obs, state, rewards, [finished] * self.n_agents, infos, available

    def close(self) -> None:
        self.root.close()

    def render(self) -> Any:
        return self.root.render()


class HeterogeneousSumoInterface(SumoEnvInterface):
    def __init__(self, cfg: SumoEnvConfig):
        self.config = cfg
        super().__init__(cfg)

    @property
    def obs_dim(self) -> int:
        return cast(HeterogeneousSumoEnv, self.library_env).obs_dim

    def queues(self) -> np.ndarray:
        return cast(HeterogeneousSumoEnv, self.library_env).queues()

    def _create_environments(self, cfg: SumoEnvConfig) -> tuple[Any, SumoEnvironment]:
        library = HeterogeneousSumoEnv(cfg)
        return cast(Any, library), library.root

    def render(self) -> Any:
        return self.library_env.render()
