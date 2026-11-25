"""
趋势平稳检测器

┌─────────────────────────────────────────────────────────────────────────────┐
│ 数学公式                                                                    │
│ - 角度趋势: Δθ = |θ_t - θ_{t-W+1}|                                           │
│ - 趋势平稳判定: Δθ ≤ τ_trend_stable                                          │
│ - 崩溃判定: θ_t ∉ [θ_min, θ_max] 或 |ω̄| > τ_collapse 或 Δθ > τ_trend_diverge │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 实现思路                                                                    │
│ 1) 先做初始化与强制输出处理。                                                │
│ 2) 计算窗口统计量（度制）。                                                   │
│ 3) 若触发崩溃条件，直接返回 collapse。                                        │
│ 4) 否则仅依据趋势平稳条件判定 steady；否则 transient。                        │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 变量说明                                                                    │
│ - angle_history: 角度历史（弧度）。                                           │
│ - velocity_history: 角速度历史（rad/s）。                                     │
│ - stats.angle_trend: 窗口首尾角度差 |θ_t - θ_{t-W+1}|（度）。                 │
│ - trend_stable: 是否满足趋势平稳阈值。                                        │
│ - flags.*: 基础安全/速度/趋势崩溃信号标志。                                   │
└─────────────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

from typing import Any

from ..config import PhaseType, TransientDetectorConfig
from .base import BaseSteadyDetector


class TrendSteadyDetector(BaseSteadyDetector):
    """趋势平稳检测器（单一指标）"""

    def __init__(self, config: TransientDetectorConfig) -> None:
        super().__init__(config)

    def detect(
        self, angle_history: list[float], velocity_history: list[float]
    ) -> PhaseType | dict[str, Any]:
        forced = self._handle_forced()
        if forced is not None:
            return forced

        window_ready = len(angle_history) >= self.config.window_size
        initializing = self._handle_initializing(window_ready)
        if initializing is not None:
            return initializing

        stats = self._compute_stats(angle_history, velocity_history)
        flags = self._base_flags(stats)

        # ─────────────── 速度/方差相关标志（用于 debug 输出） ───────────────
        flags.angular_velocity_mean_low = (
            stats.angular_velocity_mean_abs <= self.config.delta_steady_deg
        )
        flags.angle_var_low = stats.angle_variance <= self.config.angle_variance_threshold_deg
        flags.angle_var_high = not flags.angle_var_low
        flags.angular_velocity_var_high = (
            stats.angular_velocity_variance
            > self.config.angular_velocity_variance_threshold_deg
        )

        # ─────────────── 核心判定：趋势平稳 ───────────────
        trend_stable = stats.angle_trend <= self.config.trend_stable_threshold_deg
        is_collapse = flags.out_of_bounds or flags.high_velocity or flags.trend_diverging
        phase: PhaseType = "collapse" if is_collapse else ("steady" if trend_stable else "transient")

        if self._debug_mode:
            return self._build_debug_dict(
                phase=phase,
                stats=stats,
                flags=flags,
                extra={"trend_stable": trend_stable},
            )
        return phase
