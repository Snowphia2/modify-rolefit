"""
MultiWalkerEnvBase 模板方法测试
"""

import numpy as np

from mmarl.framework.envs.multiwalker.harl.multiwalker_base_env import MultiWalkerEnvBase


class DummyMultiWalkerEnv(MultiWalkerEnvBase):
    """最小化的测试环境，用于验证模板方法调用顺序"""

    def __init__(self) -> None:
        self.n_walkers = 2
        self.hook_order: list[str] = []

    def _update_dynamics(self) -> None:
        self.hook_order.append("update")

    def _compute_observations(self) -> tuple[np.ndarray, list]:
        self.hook_order.append("obs")
        xpos = np.zeros(self.n_walkers)
        obs = [np.array([0.0]) for _ in range(self.n_walkers)]
        return xpos, obs

    def _compute_base_rewards(self, obs: list) -> np.ndarray:
        self.hook_order.append("base")
        return np.zeros(self.n_walkers)

    def _compute_extra_rewards(self) -> float:
        self.hook_order.append("extra")
        return 1.0

    def _compute_scroll(self, xpos: np.ndarray) -> None:
        self.hook_order.append("scroll")

    def _compute_termination(self, rewards: np.ndarray) -> tuple[list, np.ndarray]:
        self.hook_order.append("term")
        return [False] * self.n_walkers, rewards

    def _on_custom_hook(self) -> None:
        self.hook_order.append("custom")


def test_scroll_subroutine_template_flow() -> None:
    """验证模板方法调用顺序与奖励叠加行为"""
    env = DummyMultiWalkerEnv()

    rewards, done, obs = env.scroll_subroutine()

    assert np.allclose(rewards, np.array([1.0, 1.0]))
    assert done == [False, False]
    assert len(obs) == env.n_walkers
    assert env.hook_order == [
        "update",
        "obs",
        "base",
        "extra",
        "scroll",
        "term",
        "custom",
    ]
