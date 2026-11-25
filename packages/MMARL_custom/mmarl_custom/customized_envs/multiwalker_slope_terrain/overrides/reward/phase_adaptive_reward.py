"""
斜坡地形阶段化动态奖励整形器

根据系统阶段（稳态/暂态/崩溃）计算不同的奖励，
实现 PDF 中描述的"环节 3：阶段化动态奖励"。

Slope 专用实现，便于后续独立微调。
"""

import numpy as np

from .config import PhaseAdaptiveRewardConfig


class PhaseAdaptiveRewardShaper:
    """
    阶段化动态奖励整形器

    根据 system_phase_code 选择不同的奖励计算策略：
    - 稳态期 (0)：惩罚角速度均值和角度方差，鼓励平滑运行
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
        angle_history: list[float],
        velocity_history: list[float],
    ) -> float:
        """
        根据系统阶段计算奖励（统一语义版本）

        统一使用三个基础指标（速度、方差、趋势），根据阶段调整权重，
        避免奖励函数在阶段切换时的不连续性。

        :param phase: 系统阶段编码（0=稳态, 1=暂态, 2=崩溃）
        :param angle_history: 角度历史（弧度）
        :param velocity_history: 角速度历史（rad/s）
        :return: 阶段化奖励值
        """
        # ════════════════════════════════════════════════════════════════
        # 边界检查：数据不足时返回 0
        # ════════════════════════════════════════════════════════════════
        if len(angle_history) < 2 or len(velocity_history) < 2:
            return 0.0

        # ════════════════════════════════════════════════════════════════
        # 崩溃阶段：直接返回强惩罚
        # ════════════════════════════════════════════════════════════════
        if phase == 2:  # collapse
            return self.config.collapse_penalty * self.config.global_scale

        # ════════════════════════════════════════════════════════════════
        # 暂态阶段：直接返回固定惩罚
        # ════════════════════════════════════════════════════════════════
        if phase == 1:  # transient
            return -self.config.transient_penalty * self.config.global_scale

        # ════════════════════════════════════════════════════════════════
        # 稳态阶段：惩罚波动，鼓励平滑运行
        # ════════════════════════════════════════════════════════════════
        angles = np.array(angle_history)
        velocities = np.array(velocity_history)

        # 指标 1：角速度均值的绝对值（越小越好）
        mean_velocity_abs = np.abs(np.mean(velocities))

        # 指标 2：角度方差（越小越好）
        angle_variance = np.var(angles)

        # 指标 3：趋势指标 ω·α（只惩罚发散，不惩罚回稳）
        if len(velocities) >= 3:
            accelerations = np.diff(velocities)
            velocities_aligned = velocities[1:]
            trend = np.mean(velocities_aligned * accelerations)
            # 只惩罚正值（发散），负值（回稳）不惩罚
            trend_penalty = max(trend, 0.0)
        else:
            trend_penalty = 0.0

        # 稳态权重：重点惩罚波动
        w_v, w_var, w_trend = 0.4, 0.4, 0.2

        # ════════════════════════════════════════════════════════════════
        # 统一公式：三个指标加权求和
        # ════════════════════════════════════════════════════════════════
        reward = -(
            w_v * mean_velocity_abs / self.config.velocity_scale
            + w_var * angle_variance / self.config.variance_scale
            + w_trend * trend_penalty / self.config.trend_scale
        )

        return reward * self.config.global_scale
