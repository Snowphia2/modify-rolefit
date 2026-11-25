"""GD stability reward adapted to the ten-VSG frequency spread.

The phase and reward equations follow
``/root/autodl-tmp/proj/26-mmarl/packages/MMARL_custom/mmarl_custom/stability_signal/signal.py``
at SHA-256 ``c6aeda6672e5e375d39577616c3fdfcdbcd74d36f986c388dde7476b1620048b``.
Only the GD term is computed here. The original MAPDN voltage and reactive-power
reward is not part of this module.
"""

from __future__ import annotations

from collections import deque
import math

import numpy as np


class GDReward:
    """Shared GD reward from the ten-machine frequency spread in Hz.

    The normalized signal is ``spread_hz / 0.01``. Its stable center is zero
    and its dead-zone radius is one, corresponding to 0.01 Hz. Until the
    history reaches ``window`` samples, RMS values use available samples only;
    this matches the source implementation and avoids artificial zero padding.
    """

    def __init__(self, window: int = 20) -> None:
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0 or window % 2:
            raise ValueError("window must be a positive even integer")
        self.window = window
        self._half = window // 2
        self._errors: deque[float] = deque(maxlen=window)

    def reset(self) -> None:
        """Forget the previous episode's error history."""
        self._errors.clear()

    @staticmethod
    def _rms(values: list[float]) -> float:
        return math.sqrt(sum(value * value for value in values) / len(values)) if values else 0.0

    @staticmethod
    def _sigmoid(value: float) -> float:
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-value))
        exp_value = math.exp(value)
        return exp_value / (1.0 + exp_value)

    @staticmethod
    def _softplus(value: float) -> float:
        return max(value, 0.0) + math.log1p(math.exp(-abs(value)))

    def step(self, frequency_spread_hz: float) -> tuple[float, np.ndarray]:
        """Return the GD reward and ``[d, g, p_stable, p_transient, p_collapse]``."""
        spread = float(frequency_spread_hz)
        if not math.isfinite(spread) or spread < 0.0:
            raise ValueError("frequency_spread_hz must be finite and nonnegative")

        # Source dead-zone error with y_stable=0 and epsilon_stable=1.
        error = max(spread / 0.01 - 1.0, 0.0)
        self._errors.append(error)
        history = list(self._errors)
        old_end = max(0, len(history) - self._half)
        d_old = self._rms(history[:old_end])
        d = self._rms(history[old_end:])
        g = math.log((d + 1e-6) / (d_old + 1e-6))

        s_stable = math.exp(-d)
        nonstable = 1.0 - s_stable
        s_transient = nonstable * self._sigmoid(-g)
        s_collapse = nonstable * self._sigmoid(g)
        normalizer = s_stable + s_transient + s_collapse + 1e-8
        p_stable = s_stable / normalizer
        p_transient = s_transient / normalizer
        p_collapse = s_collapse / normalizer

        growth_cost = self._softplus(g)
        reward = (
            p_stable * (-d)
            + p_transient * (-growth_cost)
            + p_collapse * (-d - growth_cost)
        )
        features = np.array([d, g, p_stable, p_transient, p_collapse], dtype=np.float64)
        return float(reward), features
