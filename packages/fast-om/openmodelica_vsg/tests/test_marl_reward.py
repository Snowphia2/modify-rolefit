"""Behavioral checks for the local MAPDN-GD frequency-spread adaptation."""

import numpy as np
import pytest

from openmodelica_vsg.marl.reward import GDReward


def test_stable_dead_zone_has_zero_gd_reward() -> None:
    gd = GDReward()
    for spread in (0.0, 0.005, 0.01) * 8:
        reward, features = gd.step(spread)
        assert reward == 0.0
        assert features[0] == 0.0
        assert features[1] == 0.0
        assert features[2] > 0.999999
        assert np.all(np.isfinite(features))


def test_increasing_frequency_spread_is_penalized() -> None:
    low, high = GDReward(), GDReward()
    for _ in range(10):
        low.step(0.01)
        high.step(0.01)
    low_reward, _ = low.step(0.02)
    high_reward, features = high.step(0.03)
    assert high_reward < low_reward < 0.0
    assert features[0] > 0.0
    assert features[1] > 0.0
    assert features[4] > features[3]


def test_reset_clears_history_and_large_input_stays_finite() -> None:
    gd = GDReward()
    for _ in range(20):
        gd.step(10.0)
    gd.reset()
    reward, features = gd.step(0.0)
    assert reward == 0.0
    assert features[0] == 0.0
    reward, features = gd.step(100.0)
    assert np.isfinite(reward)
    assert np.all(np.isfinite(features))


@pytest.mark.parametrize("window", [0, 1, -2, 2.5, True])
def test_window_requires_positive_even_integer(window: object) -> None:
    with pytest.raises(ValueError):
        GDReward(window=window)
