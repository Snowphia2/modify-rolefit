"""
能量/波动一致性检测器

┌─────────────────────────────────────────────────────────────────────────────┐
│ 数学公式                                                                    │
│ - 角度方差: Var(θ)                                                          │
│ - 角速度方差: Var(ω)                                                        │
│ - 能量/波动一致性: Var(θ) ≤ τ_var_θ 且 Var(ω) ≤ τ_var_ω                       │
│ - 崩溃判定: θ_t ∉ [θ_min, θ_max] 或 |ω̄| > τ_collapse 或 Δθ > τ_trend_diverge │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 实现思路                                                                    │
│ 1) 先处理初始化与强制输出。                                                  │
│ 2) 计算窗口统计量（度制）。                                                   │
│ 3) 若触发崩溃条件，直接返回 collapse。                                        │
│ 4) 否则仅以方差一致性判定 steady；否则 transient。                            │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│ 变量说明                                                                    │
│ - angle_history: 角度历史（弧度）。                                           │
│ - velocity_history: 角速度历史（rad/s）。                                     │
│ - flags.angle_var_low: Var(θ) ≤ τ_var_θ。                                     │
│ - flags.angular_velocity_var_high: Var(ω) > τ_var_ω。                         │
│ - energy_stable: 方差一致性是否满足稳态。                                      │
└─────────────────────────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

from typing import Any

from ..config import PhaseType, TransientDetectorConfig
from .base import BaseSteadyDetector


class EnergySteadyDetector(BaseSteadyDetector):
    """能量稳定检测器（单一指标）"""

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

        # ─────────────── 核心判定：能量/波动一致性 ───────────────
        energy_stable = flags.angle_var_low and not flags.angular_velocity_var_high
        is_collapse = flags.out_of_bounds or flags.high_velocity or flags.trend_diverging
        phase: PhaseType = "collapse" if is_collapse else ("steady" if energy_stable else "transient")

        if self._debug_mode:
            return self._build_debug_dict(
                phase=phase,
                stats=stats,
                flags=flags,
                extra={"energy_stable": energy_stable},
            )
        return phase
