"""
阶段化动态奖励整形器

根据系统阶段（稳态/暂态/崩溃）计算不同的奖励，
实现稳态/暂态自适应奖励机制。
"""

import numpy as np

from .config import PhaseAdaptiveRewardConfig


class PhaseAdaptiveRewardShaper:
    """
    阶段化动态奖励整形器

    根据 phase 选择不同的奖励计算策略：
    - 稳态期 (0)：惩罚速度和方差，鼓励平滑运行
    - 暂态期 (1)：鼓励回稳趋势，容忍短期波动
    - 崩溃期 (2)：强惩罚，促使智能体学习避免崩溃
    """

    def __init__(self, config: PhaseAdaptiveRewardConfig | None = None):
        """
        初始化奖励整形器

        :param config: 奖励配置，None 时使用默认配置
        """
        self.config = config or PhaseAdaptiveRewardConfig()

    def compute(
        self,
        phase: int,
        state_history: list[float],
        derivative_history: list[float],
    ) -> float:
        """
        根据系统阶段计算奖励

        统一使用三个基础指标（速度、方差、趋势），根据阶段调整权重，
        避免奖励函数在阶段切换时的不连续性。

        :param phase: 系统阶段编码（0=稳态, 1=暂态, 2=崩溃, -1=初始化）
        :param state_history: 状态历史
        :param derivative_history: 一阶导数历史
        :return: 阶段化奖励值
        """
        # ════════════════════════════════════════════════════════════════
        # 边界检查
        # ════════════════════════════════════════════════════════════════
        if len(state_history) < 2 or len(derivative_history) < 2:
            return 0.0

        # 初始化阶段：不给奖励
        if phase == -1:
            return 0.0

        # ════════════════════════════════════════════════════════════════
        # 崩溃阶段：直接返回强惩罚
        # ════════════════════════════════════════════════════════════════
        if phase == 2:  # collapse
            return self.config.collapse_penalty * self.config.global_scale

        # ════════════════════════════════════════════════════════════════
        # 统一计算三个基础指标
        # ════════════════════════════════════════════════════════════════
        states = np.array(state_history)
        derivatives = np.array(derivative_history)

        # 指标 1：速度均值的绝对值（越小越好）
        mean_derivative_abs = np.abs(np.mean(derivatives))

        # 指标 2：状态方差（越小越好）
        state_variance = np.var(states)

        # 指标 3：趋势指标 v·a（只惩罚发散，不惩罚回稳）
        if len(derivatives) >= 3:
            accelerations = np.diff(derivatives)
            derivatives_aligned = derivatives[1:]
            trend = np.mean(derivatives_aligned * accelerations)
            trend_penalty = max(trend, 0.0)
        else:
            trend_penalty = 0.0

        # ════════════════════════════════════════════════════════════════
        # 根据阶段选择权重
        # ════════════════════════════════════════════════════════════════
        if phase == 0:  # steady：重点惩罚波动
            w_v, w_var, w_trend = 0.4, 0.4, 0.2
        else:  # transient (phase == 1)：重点惩罚发散趋势
            w_v, w_var, w_trend = 0.2, 0.2, 0.6

        # ════════════════════════════════════════════════════════════════
        # 统一公式：三个指标加权求和
        # ════════════════════════════════════════════════════════════════
        reward = -(
            w_v * mean_derivative_abs / self.config.velocity_scale
            + w_var * state_variance / self.config.variance_scale
            + w_trend * trend_penalty / self.config.trend_scale
        )

        return float(reward * self.config.global_scale)
