"""
组合稳态检测器

┌─────────────────────────────────────────────────────────────────────────────┐
│ 数学公式                                                                    │
│ - 趋势平稳: Δθ ≤ τ_trend_stable                                              │
│ - 能量一致: Var(θ) ≤ τ_var_θ 且 Var(ω) ≤ τ_var_ω                              │
│ - 速度零偏: |ω̄| ≤ τ_bias                                                     │
│ - 组合稳态: trend_stable ∧ energy_stable ∧ velocity_zero_bias                 │
│ - 持续性: 连续 K 步满足组合稳态 ⇒ steady                                      │
│ - 崩溃判定: θ_t ∉ [θ_min, θ_max] 或 |ω̄| > τ_collapse 或 Δθ > τ_trend_diverge │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 实现思路                                                                    │
│ 1) 先处理初始化与强制输出，并重置持续性计数。                                 │
│ 2) 计算窗口统计量（度制）。                                                   │
│ 3) 若触发崩溃条件，直接返回 collapse 并清零计数。                             │
│ 4) 否则计算三项稳态信号并做 AND 组合。                                        │
│ 5) 通过持续性计数器达到 K 步才输出 steady；否则 transient。                   │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 变量说明                                                                    │
│ - trend_stable: 趋势平稳信号。                                                │
│ - energy_stable: 能量/波动一致信号。                                          │
│ - velocity_zero_bias: 速度零偏置信号。                                        │
│ - steady_raw: 三信号 AND 的原始稳态判定。                                     │
│ - steady_sustain_count: 连续满足 steady_raw 的步数。                          │
│ - steady_sustained: 是否达到持续性阈值 K。                                    │
└─────────────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

from typing import Any

from ..config import PhaseType, TransientDetectorConfig
from .base import BaseSteadyDetector, SustainCounter


class CombinedSteadyDetector(BaseSteadyDetector):
    """组合稳态检测器（多指标 + 持续性）"""

    def __init__(self, config: TransientDetectorConfig) -> None:
        super().__init__(config)
        self._sustain_counter = SustainCounter(config.steady_sustain_steps)

    def detect(
        self, angle_history: list[float], velocity_history: list[float]
    ) -> PhaseType | dict[str, Any]:
        forced = self._handle_forced()
        if forced is not None:
            self._sustain_counter.reset()
            return forced

        window_ready = len(angle_history) >= self.config.window_size
        initializing = self._handle_initializing(window_ready)
        if initializing is not None:
            self._sustain_counter.reset()
            return initializing

        stats = self._compute_stats(angle_history, velocity_history)
        flags = self._base_flags(stats)

        # ─────────────── 速度/方差相关标志（用于 debug 输出） ───────────────
        flags.angular_velocity_mean_low = (
            stats.angular_velocity_mean_abs <= self.config.velocity_bias_threshold_deg
        )
        flags.angle_var_low = stats.angle_variance <= self.config.angle_variance_threshold_deg
        flags.angle_var_high = not flags.angle_var_low
        flags.angular_velocity_var_high = (
            stats.angular_velocity_variance
            > self.config.angular_velocity_variance_threshold_deg
        )

        # ─────────────── 三信号组合判定 ───────────────
        trend_stable = stats.angle_trend <= self.config.trend_stable_threshold_deg
        energy_stable = flags.angle_var_low and not flags.angular_velocity_var_high
        velocity_zero_bias = flags.angular_velocity_mean_low

        is_collapse = flags.out_of_bounds or flags.high_velocity or flags.trend_diverging
        if is_collapse:
            self._sustain_counter.reset()
            phase: PhaseType = "collapse"
        else:
            steady_raw = trend_stable and energy_stable and velocity_zero_bias
            steady_count, steady_sustained = self._sustain_counter.update(steady_raw)
            phase = "steady" if steady_sustained else "transient"

        if self._debug_mode:
            return self._build_debug_dict(
                phase=phase,
                stats=stats,
                flags=flags,
                extra={
                    "trend_stable": trend_stable,
                    "energy_stable": energy_stable,
                    "velocity_zero_bias": velocity_zero_bias,
                    "steady_sustain_count": self._sustain_counter.count(),
                    "steady_sustained": phase == "steady",
                },
            )
        return phase
