"""
稳态检测器基础能力

提供窗口统计与统一调试输出格式。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import PhaseType, TransientDetectorConfig


@dataclass(frozen=True)
class WindowStats:
    """窗口统计量（角度/角速度统一为度单位）"""

    angle_mean: float
    angle_variance: float
    angular_velocity_mean: float
    angular_velocity_mean_abs: float
    angular_velocity_variance: float
    angle_trend: float
    current_angle: float

    @classmethod
    def zeros(cls) -> "WindowStats":
        return cls(
            angle_mean=0.0,
            angle_variance=0.0,
            angular_velocity_mean=0.0,
            angular_velocity_mean_abs=0.0,
            angular_velocity_variance=0.0,
            angle_trend=0.0,
            current_angle=0.0,
        )


@dataclass
class DecisionFlags:
    """统一的调试标志位"""

    angular_velocity_mean_low: bool = False
    angle_var_low: bool = False
    angle_var_high: bool = False
    angular_velocity_var_high: bool = False
    mean_angle_shift_significant: bool = False
    transient_signal: bool = False
    out_of_bounds: bool = False
    high_velocity: bool = False
    trend_diverging: bool = False


class SustainCounter:
    """持续性计数器"""

    def __init__(self, sustain_steps: int) -> None:
        self._sustain_steps = max(1, sustain_steps)
        self._count = 0

    def reset(self) -> None:
        self._count = 0

    def count(self) -> int:
        return self._count

    def update(self, is_steady: bool) -> tuple[int, bool]:
        if is_steady:
            self._count += 1
        else:
            self._count = 0
        return self._count, self._count >= self._sustain_steps


class BaseSteadyDetector:
    """稳态检测器基类（仅包含通用逻辑）"""

    def __init__(self, config: TransientDetectorConfig) -> None:
        self.config = config
        self._debug_mode: bool = False
        self._force_phase: PhaseType | None = None

    def _handle_forced(self) -> PhaseType | dict[str, Any] | None:
        if self._force_phase is None:
            return None
        if self._debug_mode:
            return self._build_debug_dict(
                phase=self._force_phase,
                stats=WindowStats.zeros(),
                flags=DecisionFlags(),
                extra={"_forced": True},
            )
        return self._force_phase

    def _handle_initializing(self, window_ready: bool) -> PhaseType | dict[str, Any] | None:
        if window_ready:
            return None
        if self._debug_mode:
            return self._build_debug_dict(
                phase="initializing",
                stats=WindowStats.zeros(),
                flags=DecisionFlags(),
            )
        return "initializing"

    def _compute_stats(
        self, angle_history: list[float], velocity_history: list[float]
    ) -> WindowStats:
        window = self.config.window_size
        angles_rad = np.array(angle_history[-window:])
        velocities_rad_s = np.array(velocity_history[-window:])

        angles_deg = np.rad2deg(angles_rad)
        velocities_deg_s = np.rad2deg(velocities_rad_s)

        angle_mean = float(np.mean(angles_deg))
        angle_variance = float(np.var(angles_deg))
        angular_velocity_mean = float(np.mean(velocities_deg_s))
        angular_velocity_mean_abs = abs(angular_velocity_mean)
        angular_velocity_variance = float(np.var(velocities_deg_s))
        angle_trend = abs(angles_deg[-1] - angles_deg[0])
        current_angle = float(angles_deg[-1])

        return WindowStats(
            angle_mean=angle_mean,
            angle_variance=angle_variance,
            angular_velocity_mean=angular_velocity_mean,
            angular_velocity_mean_abs=angular_velocity_mean_abs,
            angular_velocity_variance=angular_velocity_variance,
            angle_trend=angle_trend,
            current_angle=current_angle,
        )

    def _base_flags(self, stats: WindowStats) -> DecisionFlags:
        out_of_bounds = (
            stats.current_angle < self.config.safe_range_deg[0]
            or stats.current_angle > self.config.safe_range_deg[1]
        )
        high_velocity = stats.angular_velocity_mean_abs > self.config.delta_collapse_deg
        trend_diverging = stats.angle_trend > self.config.trend_threshold_deg
        return DecisionFlags(
            out_of_bounds=out_of_bounds,
            high_velocity=high_velocity,
            trend_diverging=trend_diverging,
        )

    def _build_debug_dict(
        self,
        phase: PhaseType,
        stats: WindowStats,
        flags: DecisionFlags,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        debug = {
            "phase": phase,
            "angle_mean": stats.angle_mean,
            "angle_variance": stats.angle_variance,
            "angular_velocity_mean": stats.angular_velocity_mean,
            "angular_velocity_mean_abs": stats.angular_velocity_mean_abs,
            "angular_velocity_variance": stats.angular_velocity_variance,
            "angle_trend": stats.angle_trend,
            "mean_angle_shift": 0.0,
            "angular_velocity_mean_low": flags.angular_velocity_mean_low,
            "angle_var_low": flags.angle_var_low,
            "angle_var_high": flags.angle_var_high,
            "angular_velocity_var_high": flags.angular_velocity_var_high,
            "mean_angle_shift_significant": flags.mean_angle_shift_significant,
            "transient_signal": flags.transient_signal,
            "out_of_bounds": flags.out_of_bounds,
            "high_velocity": flags.high_velocity,
            "trend_diverging": flags.trend_diverging,
        }
        if extra:
            debug.update(extra)
        return debug
