"""阶段化奖励整形器测试"""

from mmarl.framework.core.env.components.transient.reward import PhaseAdaptiveRewardShaper
from mmarl.framework.core.env.components.transient.config import PhaseAdaptiveRewardConfig


def test_reward_initializing_returns_zero():
    shaper = PhaseAdaptiveRewardShaper()
    reward = shaper.compute(-1, [0.0, 0.0], [0.0, 0.0])
    assert reward == 0.0


def test_reward_collapse_penalty():
    cfg = PhaseAdaptiveRewardConfig(collapse_penalty=-99.0, global_scale=1.0)
    shaper = PhaseAdaptiveRewardShaper(cfg)
    reward = shaper.compute(2, [0.0, 0.0], [0.0, 0.0])
    assert reward == -99.0


def test_reward_steady_vs_transient_differs():
    shaper = PhaseAdaptiveRewardShaper()
    states = [0.0, 0.1, 0.2, 0.1]
    derivatives = [0.1, 0.1, 0.1, 0.1]

    steady = shaper.compute(0, states, derivatives)
    transient = shaper.compute(1, states, derivatives)

    assert steady != transient
