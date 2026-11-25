"""
暂态判定器

基于有界震荡和趋势性偏离的暂态判定算法。
适应地形坡度，不依赖角度绝对值。

核心理念：
- 稳态 = 系统在某个平衡点附近保持有界震荡（不要求衰减）
- 暂态 = 系统从一个平衡点迁移到另一个
- 崩溃 = 系统失去控制，急剧偏离平衡点
"""

from typing import Any
import numpy as np

from .config import TransientDetectorConfig, PhaseType


class TransientDetector:
    """
    暂态判定器（无状态版本）

    通过 info 传递历史数据，外部调用 detect() 方法判定阶段。

    判定逻辑：
    1. 崩溃：角度越界 OR 角速度过大 OR 趋势性偏离
    2. 稳态：角速度小 AND 有界震荡（方差小）
    3. 暂态：其他情况
    """

    def __init__(self, config: TransientDetectorConfig):
        """
        初始化判定器

        :param config: 判定器配置
        """
        self.config = config
        # 调试模式标志（用于返回中间值）
        self._debug_mode: bool = False
        # 强制输出阶段（设置后跳过判定逻辑，直接返回该阶段）
        self._force_phase: PhaseType | None = None

    def detect(
        self,
        angle_history: list[float],  # 弧度
        velocity_history: list[float],  # rad/s
    ) -> PhaseType | dict[str, Any]:
        """
        根据历史数据判定系统阶段

        判定逻辑：
        1. 崩溃：角度越界 OR 角速度过大 OR 趋势性偏离（窗口内角度变化过大）
        2. 稳态：角速度小 AND 有界震荡（方差小于阈值）
        3. 暂态：其他情况

        :param angle_history: 角度历史（弧度）
        :param velocity_history: 角速度历史（rad/s）
        :return: 系统阶段或调试信息字典
        """
        # ═══════════════════════════════════════════════════
        # 强制输出模式：跳过判定逻辑，直接返回指定阶段
        # ═══════════════════════════════════════════════════
        if self._force_phase is not None:
            if self._debug_mode:
                return {
                    "phase": self._force_phase,
                    "mean_velocity_abs": 0.0,
                    "angle_variance": 0.0,
                    "angle_trend": 0.0,
                    "velocity_low": True,
                    "bounded_oscillation": True,
                    "out_of_bounds": False,
                    "high_velocity": False,
                    "trend_diverging": False,
                    "_forced": True,
                }
            return self._force_phase

        # 窗口未填充
        if len(angle_history) < self.config.window_size:
            if self._debug_mode:
                return {
                    "phase": "initializing",
                    "mean_velocity_abs": 0.0,
                    "angle_variance": 0.0,
                    "angle_trend": 0.0,
                    "velocity_low": False,
                    "bounded_oscillation": False,
                    "out_of_bounds": False,
                    "high_velocity": False,
                    "trend_diverging": False,
                }
            return "initializing"

        # 截取窗口并转换单位
        window = self.config.window_size
        angles_rad = np.array(angle_history[-window:])
        velocities_rad_s = np.array(velocity_history[-window:])

        # 转换为度数
        angles_deg = np.rad2deg(angles_rad)
        velocities_deg_s = np.rad2deg(velocities_rad_s)

        # ═══════════════════════════════════════════════════
        # 计算统计量
        # ═══════════════════════════════════════════════════
        current_angle = angles_deg[-1]
        mean_velocity_abs = abs(np.mean(velocities_deg_s))

        # 角度方差：用于有界震荡判定
        angle_variance = float(np.var(angles_deg))

        # 趋势性偏离：窗口内角度的总变化量
        angle_trend = abs(angles_deg[-1] - angles_deg[0])

        # ═══════════════════════════════════════════════════
        # 三层判定
        # ═══════════════════════════════════════════════════

        # Layer 1: 崩溃判定（任一条件满足）
        out_of_bounds = (
            current_angle < self.config.safe_range_deg[0]
            or current_angle > self.config.safe_range_deg[1]
        )
        high_velocity = mean_velocity_abs > self.config.delta_collapse_deg
        trend_diverging = angle_trend > self.config.trend_threshold_deg

        # Layer 2: 稳态判定（两条件同时满足）
        velocity_low = mean_velocity_abs <= self.config.delta_steady_deg
        bounded_oscillation = angle_variance <= self.config.angle_variance_threshold_deg

        # 判定阶段
        if out_of_bounds or high_velocity or trend_diverging:
            phase: PhaseType = "collapse"
        elif velocity_low and bounded_oscillation:
            phase = "steady"
        else:
            phase = "transient"

        # 返回结果
        if self._debug_mode:
            return {
                "phase": phase,
                "mean_velocity_abs": float(mean_velocity_abs),
                "angle_variance": float(angle_variance),
                "angle_trend": float(angle_trend),
                "velocity_low": bool(velocity_low),
                "bounded_oscillation": bool(bounded_oscillation),
                "out_of_bounds": bool(out_of_bounds),
                "high_velocity": bool(high_velocity),
                "trend_diverging": bool(trend_diverging),
            }
        else:
            return phase
