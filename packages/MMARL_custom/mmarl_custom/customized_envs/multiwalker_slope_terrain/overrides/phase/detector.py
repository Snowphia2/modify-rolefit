"""
斜坡地形暂态判定器（多稳态迁移版本）

基于有界震荡和趋势性偏离的暂态判定算法。
适应地形坡度，不依赖角度绝对值。

核心理念：
- 稳态 = 系统在某个平衡点附近保持有界震荡（角度变化率接近0 + 角度波动受控）
- 暂态 = 系统从一个平衡点迁移到另一个（均值离开旧稳态 + 波动增大）
- 崩溃 = 系统失去控制，急剧偏离平衡点

多稳态支持：
- 平地与上坡各自有稳定均值，但均值不同
- 通过跟踪上一次稳态的均值/方差，识别稳态迁移
"""

from typing import Any
import numpy as np

from .config import TransientDetectorConfig, PhaseType
from .detectors import (
    CombinedSteadyDetector,
    EnergySteadyDetector,
    TrendSteadyDetector,
    VelocityZeroBiasDetector,
)


class TransientDetector:
    """
    暂态判定器（有状态版本，支持多稳态迁移）

    通过 info 传递历史数据，外部调用 detect() 方法判定阶段。
    内部维护上一次稳态的参考均值和方差，用于识别稳态迁移。

    判定逻辑：
    1. 崩溃：角度越界 OR 角速度过大 OR 趋势性偏离
    2. 稳态：角速度小 + 有界震荡 + 非稳态迁移（均值未明显偏移）
       - 进入稳态时更新稳态参考值（用于下一次稳态迁移检测）
    3. 暂态：其余情况，重点由“均值偏移 + 方差升高”触发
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

        # ═══════════════════════════════════════════════════
        # 状态：上一次稳态的参考值（用于多稳态迁移检测）
        # ═══════════════════════════════════════════════════
        self._steady_angle_mean_deg: float | None = None  # 上一次稳态的角度均值（度）
        self._steady_angle_variance_deg2: float | None = (
            None  # 上一次稳态的角度方差（度²）
        )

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
                    "angle_mean": 0.0,
                    "angle_variance": 0.0,
                    "angular_velocity_mean": 0.0,
                    "angular_velocity_mean_abs": 0.0,
                    "angular_velocity_variance": 0.0,
                    "angle_trend": 0.0,
                    "mean_angle_shift": 0.0,
                    "angular_velocity_mean_low": True,
                    "angle_var_low": True,
                    "angle_var_high": False,
                    "angular_velocity_var_high": False,
                    "mean_angle_shift_significant": False,
                    "out_of_bounds": False,
                    "high_velocity": False,
                    "trend_diverging": False,
                    "_forced": True,
                    "_steady_angle_mean_deg": self._steady_angle_mean_deg,
                    "_steady_angle_variance_deg2": self._steady_angle_variance_deg2,
                }
            return self._force_phase

        # 窗口未填充
        if len(angle_history) < self.config.window_size:
            if self._debug_mode:
                return {
                    "phase": "initializing",
                    "angle_mean": 0.0,
                    "angle_variance": 0.0,
                    "angular_velocity_mean": 0.0,
                    "angular_velocity_mean_abs": 0.0,
                    "angular_velocity_variance": 0.0,
                    "angle_trend": 0.0,
                    "mean_angle_shift": 0.0,
                    "angular_velocity_mean_low": False,
                    "angle_var_low": False,
                    "angle_var_high": False,
                    "angular_velocity_var_high": False,
                    "mean_angle_shift_significant": False,
                    "out_of_bounds": False,
                    "high_velocity": False,
                    "trend_diverging": False,
                    "_steady_angle_mean_deg": self._steady_angle_mean_deg,
                    "_steady_angle_variance_deg2": self._steady_angle_variance_deg2,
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
        # 统计量定义（统一命名：angle_* / angular_velocity_*）
        # ═══════════════════════════════════════════════════
        # angle：角度序列（度）
        current_angle = angles_deg[-1]  # 当前角度（度）
        angle_mean = float(np.mean(angles_deg))  # 窗口均值（度）
        angle_variance = float(np.var(angles_deg))  # 窗口方差（度²）

        # angular_velocity：角速度序列（度/秒）
        angular_velocity_mean = float(np.mean(velocities_deg_s))  # 均值（度/秒）
        angular_velocity_mean_abs = abs(angular_velocity_mean)  # 均值绝对值（度/秒）
        angular_velocity_variance = float(np.var(velocities_deg_s))  # 方差（度²/秒²）

        # 趋势性偏离：窗口首尾角度差（度）
        angle_trend = abs(angles_deg[-1] - angles_deg[0])

        # 均值偏移：当前均值相对“上一次稳态均值”的偏移量（度）
        if self._steady_angle_mean_deg is not None:
            mean_angle_shift = abs(angle_mean - self._steady_angle_mean_deg)
        else:
            mean_angle_shift = 0.0  # 初始阶段无参考，视为未偏移

        # ═══════════════════════════════════════════════════
        # 三层判定（多稳态迁移版本）
        # ═══════════════════════════════════════════════════

        # [Layer 1] 崩溃判定（任一条件满足即崩溃）
        # - out_of_bounds：角度越界（失控）
        # - high_velocity：角速度过大（发散趋势）
        # - trend_diverging：窗口内角度明显偏离
        out_of_bounds = (
            current_angle < self.config.safe_range_deg[0]
            or current_angle > self.config.safe_range_deg[1]
        )
        high_velocity = angular_velocity_mean_abs > self.config.delta_collapse_deg
        trend_diverging = angle_trend > self.config.trend_threshold_deg

        # [Layer 2] 稳态判定信号（低速 + 低方差 + 非稳态迁移）
        # - angular_velocity_mean_low：角速度均值小（变化率接近0）
        # - angle_var_low：角度有界震荡（小方差）
        # - mean_angle_shift_significant：均值是否显著偏移（稳态迁移）
        angular_velocity_mean_low = (
            angular_velocity_mean_abs <= self.config.delta_steady_deg
        )
        angle_var_low = angle_variance <= self.config.angle_variance_threshold_deg
        mean_angle_shift_significant = (
            mean_angle_shift > self.config.mean_shift_threshold_deg
        )

        # [Layer 3] 暂态判定信号（偏移 + 波动）
        # - angle_var_high：角度方差明显升高
        # - angular_velocity_var_high：角速度方差明显升高
        angle_var_high = angle_variance > self.config.angle_variance_threshold_deg
        angular_velocity_var_high = (
            angular_velocity_variance
            > self.config.angular_velocity_variance_threshold_deg
        )
        transient_signal = (
            mean_angle_shift_significant or angle_var_high or angular_velocity_var_high
        )

        # 判定阶段（最少分支、语义直观）
        if out_of_bounds or high_velocity or trend_diverging:
            phase: PhaseType = "collapse"
        elif (
            angular_velocity_mean_low
            and angle_var_low
            and not mean_angle_shift_significant
            and not angular_velocity_var_high
        ):
            # 稳态：更新参考值
            phase = "steady"
            self._steady_angle_mean_deg = angle_mean
            self._steady_angle_variance_deg2 = angle_variance
        elif transient_signal:
            # 暂态：均值偏移/方差升高触发
            phase = "transient"
        else:
            # 暂态兜底：未满足稳态但也未触发显式暂态信号
            phase = "transient"

        # 返回结果
        if self._debug_mode:
            return {
                "phase": phase,
                "angle_mean": float(angle_mean),
                "angle_variance": float(angle_variance),
                "angular_velocity_mean": float(angular_velocity_mean),
                "angular_velocity_mean_abs": float(angular_velocity_mean_abs),
                "angular_velocity_variance": float(angular_velocity_variance),
                "angle_trend": float(angle_trend),
                "mean_angle_shift": float(mean_angle_shift),
                "angular_velocity_mean_low": bool(angular_velocity_mean_low),
                "angle_var_low": bool(angle_var_low),
                "angle_var_high": bool(angle_var_high),
                "angular_velocity_var_high": bool(angular_velocity_var_high),
                "mean_angle_shift_significant": bool(mean_angle_shift_significant),
                "transient_signal": bool(transient_signal),
                "out_of_bounds": bool(out_of_bounds),
                "high_velocity": bool(high_velocity),
                "trend_diverging": bool(trend_diverging),
                "_steady_angle_mean_deg": self._steady_angle_mean_deg,
                "_steady_angle_variance_deg2": self._steady_angle_variance_deg2,
            }
        else:
            return phase


__all__ = [
    "TransientDetector",
    "TrendSteadyDetector",
    "EnergySteadyDetector",
    "VelocityZeroBiasDetector",
    "CombinedSteadyDetector",
]
