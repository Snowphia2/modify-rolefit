"""MMARLEnvInterfaceBase 行为测试"""

from dataclasses import dataclass
import numpy as np
import gymnasium as gym

from mmarl.framework.core.env.interface_base import (
    MMARLEnvInterfaceBase,
    GeneralActionType,
)


# ════════════════════════════════════════════════════════
# Dummy Env
# ════════════════════════════════════════════════════════


@dataclass
class DummyRootEnv:
    """根环境占位"""

    name: str = "dummy"


class DummyEnv(MMARLEnvInterfaceBase):
    """最小可运行 Env"""

    def __init__(self, discrete: bool = True):
        self.discrete = discrete
        self.max_cycles = 3
        self.library_env = object()
        self.root_env = DummyRootEnv()
        super().__init__()

    def step(self, actions: list[GeneralActionType]):
        self.cur_step += 1
        obs = [np.zeros(2, dtype=np.float32) for _ in self.agents]
        share_obs = [np.zeros(3, dtype=np.float32) for _ in self.agents]
        rewards = [[1.0] for _ in self.agents]
        dones = [self.cur_step >= 1 for _ in self.agents]
        infos = [{} for _ in self.agents]
        return obs, share_obs, rewards, dones, infos, self.get_avail_actions()

    def reset(self):
        self.cur_step = 0
        obs = [np.zeros(2, dtype=np.float32) for _ in self.agents]
        share_obs = [np.zeros(3, dtype=np.float32) for _ in self.agents]
        return obs, share_obs, self.get_avail_actions()

    def close(self) -> None:
        return None

    def render(self):
        return None

    def seed(self, seed: int) -> None:
        return None

    def get_num_agents(self) -> int:
        return 2

    def get_agents(self):
        return ["agent_0", "agent_1"]

    def get_single_observation_space(self, agent):
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def get_single_action_space(self, agent):
        if self.discrete:
            return gym.spaces.Discrete(3)
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    def get_single_share_observation_space(self):
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)


# ════════════════════════════════════════════════════════
# 测试用例
# ════════════════════════════════════════════════════════


def test_wrap_unwrap_repeat():
    env = DummyEnv()
    values = [1, 2]

    wrapped = env.wrap(values)
    assert wrapped["agent_0"] == 1
    assert wrapped["agent_1"] == 2

    unwrapped = env.unwrap(wrapped)
    assert unwrapped == values

    repeated = env.repeat(7)
    assert repeated == [7, 7]


def test_get_avail_actions_discrete():
    env = DummyEnv(discrete=True)
    avail = env.get_avail_actions()
    assert avail == [[1, 1, 1], [1, 1, 1]]


def test_get_avail_actions_continuous():
    env = DummyEnv(discrete=False)
    avail = env.get_avail_actions()
    assert avail is None
