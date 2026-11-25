"""
暂态判定器

基于震荡衰减和三阶导数稳定性的暂态判定算法。
通用版本，不包含环境特定的单位转换。
"""

import numpy as np

from .config import TransientDetectorConfig, PhaseType


class TransientDetector:
    """
    三阶导数暂态判定器（无状态版本）

    通过外部传入历史数据，调用 detect() 方法判定阶段。

    判定逻辑：
    1. 崩溃判定：状态越界 OR 速度过大
    2. 稳态判定：低速 AND 震荡衰减 AND 加速度稳定
    3. 暂态判定：NOT 崩溃 AND NOT 稳态
    """

    def __init__(self, config: TransientDetectorConfig | None = None):
        """
        初始化判定器

        :param config: 判定器配置，None 时使用默认配置
        """
        self.config = config or TransientDetectorConfig()

    def detect(
        self,
        state_history: list[float],
        derivative_history: list[float],
    ) -> PhaseType:
        """
        根据历史数据判定系统阶段

        判定逻辑：
        1. 速度平均值小：|mean(v)| ≤ delta_steady
        2. 震荡在衰减：Var(x_后半段) ≤ Var(x_前半段)
        3. 加速度稳定：mean(|jerk|) ≤ threshold

        :param state_history: 状态历史（已标准化）
        :param derivative_history: 一阶导数历史（已标准化）
        :return: 系统阶段
        """
        # ═══════════════════════════════════════════════════
        # 窗口未填充
        # ═══════════════════════════════════════════════════
        if len(state_history) < self.config.window_size:
            return "initializing"

        # ═══════════════════════════════════════════════════
        # 截取窗口
        # ═══════════════════════════════════════════════════
        window = self.config.window_size
        states = np.array(state_history[-window:])
        derivatives = np.array(derivative_history[-window:])

        # ═══════════════════════════════════════════════════
        # 计算统计量
        # ═══════════════════════════════════════════════════
        current_state = states[-1]
        mean_derivative = np.mean(derivatives)
        mean_derivative_abs = abs(mean_derivative)

        # 二阶导数：加速度
        accelerations = np.diff(derivatives) if len(derivatives) >= 2 else np.array([])

        # 三阶导数：jerk
        jerks = np.diff(accelerations) if len(accelerations) >= 2 else np.array([])

        # 震荡衰减判定
        if window >= 4:
            mid = window // 2
            var_early = np.var(states[:mid])
            var_recent = np.var(states[mid:])
            oscillation_decaying = var_recent <= var_early
        else:
            oscillation_decaying = False

        # 三阶导数稳定性
        if len(jerks) > 0:
            jerk_magnitude = np.mean(np.abs(jerks))
            jerk_stable = jerk_magnitude <= self.config.jerk_threshold
        else:
            jerk_stable = False

        # ═══════════════════════════════════════════════════
        # 三层判定
        # ═══════════════════════════════════════════════════
        # Layer 1: 崩溃判定
        out_of_bounds = (
            current_state < self.config.safe_range[0]
            or current_state > self.config.safe_range[1]
        )
        high_velocity = mean_derivative_abs > self.config.delta_collapse

        if out_of_bounds or high_velocity:
            return "collapse"

        # Layer 2: 稳态判定
        velocity_low = mean_derivative_abs <= self.config.delta_steady

        if velocity_low and oscillation_decaying and jerk_stable:
            return "steady"

        # Layer 3: 暂态
        return "transient"

    @staticmethod
    def phase_to_code(phase: PhaseType) -> int:
        """
        将阶段类型转换为数值编码

        :param phase: 阶段类型字符串
        :return: 0=稳态, 1=暂态, 2=崩溃, -1=初始化
        """
        mapping = {
            "steady": 0,
            "transient": 1,
            "collapse": 2,
            "initializing": -1,
        }
        return mapping.get(phase, -1)
