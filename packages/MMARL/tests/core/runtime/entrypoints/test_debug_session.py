"""BaseDebugSession 核心行为测试"""

import numpy as np
import torch
import gymnasium as gym

from mmarl.framework.core.runtime.plugins.optional.debug.session import BaseDebugSession
from mmarl.framework.core.env.interface_base import MMARLEnvInterfaceBase, GeneralActionType


class DummyActor:
    def act(self, obs, rnn_state, masks, available_actions, deterministic=True):
        action = torch.zeros((1, 1), dtype=torch.float32)
        return action, torch.zeros_like(rnn_state) if rnn_state is not None else None


class DummyRunner:
    def __init__(self):
        self.num_agents = 1
        self.recurrent_n = 0
        self.rnn_hidden_size = 1
        self.actor = [DummyActor()]

    def close(self):
        return None


class DummyEnv(MMARLEnvInterfaceBase):
    def __init__(self):
        self.discrete = True
        self.max_cycles = 1
        self.library_env = object()
        self.root_env = object()
        super().__init__()

    def step(self, actions: list[GeneralActionType]):
        obs = [np.zeros(2, dtype=np.float32)]
        share_obs = [np.zeros(2, dtype=np.float32)]
        rewards = [[0.0]]
        dones = [True]
        infos = [{}]
        return obs, share_obs, rewards, dones, infos, None

    def reset(self):
        obs = [np.zeros(2, dtype=np.float32)]
        share_obs = [np.zeros(2, dtype=np.float32)]
        return obs, share_obs, None

    def close(self):
        return None

    def render(self):
        return None

    def seed(self, seed: int):
        return None

    def get_num_agents(self):
        return 1

    def get_agents(self):
        return ["agent_0"]

    def get_single_observation_space(self, agent):
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def get_single_action_space(self, agent):
        return gym.spaces.Discrete(2)

    def get_single_share_observation_space(self):
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)


class DummySession(BaseDebugSession):
    def _get_custom_scalars(self):
        return {"custom": 1.0}

    def _get_render_frame(self):
        return None


def test_debug_session_step_flow():
    env = DummyEnv()
    runner = DummyRunner()

    session = DummySession(env, runner, tensorboard_dir=None)

    obs = session.reset()
    assert obs.shape == (1, 2)

    action = session.get_action(obs)
    assert action.shape == (1, 1)

    obs2, rewards, done, info = session.step(action)
    assert done is True
    assert rewards.shape == (1, 1)
    assert isinstance(info, dict)
