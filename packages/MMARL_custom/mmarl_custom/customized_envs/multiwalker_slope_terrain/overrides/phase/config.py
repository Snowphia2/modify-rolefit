"""
斜坡地形暂态判定器配置

Slope 专用配置，便于后续独立微调。
"""

from dataclasses import dataclass
from typing import Literal

PhaseType = Literal["steady", "transient", "collapse", "initializing"]


@dataclass
class TransientDetectorConfig:
    """
    暂态判定器配置（多稳态迁移版本）

    参数说明：
    - window_size: 滑动窗口大小（步数）
    - delta_steady_deg: 稳态角速度阈值（度/秒）
    - delta_collapse_deg: 崩溃角速度阈值（度/秒）
    - angle_variance_threshold_deg: 角度方差阈值（度²），用于有界震荡判定
    - angular_velocity_variance_threshold_deg: 角速度方差阈值（度²/秒²），用于暂态判定
    - trend_threshold_deg: 趋势阈值（度），窗口内角度变化超过此值视为崩溃趋势
    - trend_stable_threshold_deg: 趋势平稳阈值（度），窗口内角度变化小于此值视为平稳
    - mean_shift_threshold_deg: 均值偏移阈值（度），超过此值视为稳态迁移
    - velocity_bias_threshold_deg: 速度零偏置阈值（度/秒），用于速度零偏置检测
    - steady_sustain_steps: 稳态持续步数（步）
    - safe_range_deg: 安全角度范围（度）
    """

    window_size: int = 15
    delta_steady_deg: float = 3.0  # 角速度阈值（deg/s），放宽以适应斜坡震荡
    delta_collapse_deg: float = 15.0  # 崩溃角速度阈值，提高以避免暂态误判
    angle_variance_threshold_deg: float = 1.5625  # 角度方差阈值（度²），2σ=±2.5°
    angular_velocity_variance_threshold_deg: float = (
        2.0  # 角速度方差阈值（度²/秒²），暂态判定
    )
    trend_threshold_deg: float = 8.0  # 趋势阈值（度），窗口内角度变化超过此值视为崩溃
    trend_stable_threshold_deg: float = 2.0  # 趋势平稳阈值（度），窗口内角度变化小于此值视为平稳
    mean_shift_threshold_deg: float = (
        2.5  # 均值偏移阈值（度），超过此值视为稳态迁移（考虑2度自然波动）
    )
    velocity_bias_threshold_deg: float = 3.0  # 速度零偏置阈值（度/秒），与 delta_steady_deg 对齐
    steady_sustain_steps: int = 3  # 稳态持续步数（步）
    safe_range_deg: tuple[float, float] = (-30.0, 30.0)  # 放宽角度范围


def get_transient_config(env_name: str = "multiwalker") -> TransientDetectorConfig:
    """
    跨环境配置工厂（参考 PDF Table 3）

    :param env_name: 环境名称（'multiwalker', 'mapdn', 'sumo', 'overcooked'）
    :return: 对应的配置对象
    """
    configs = {
        "multiwalker": TransientDetectorConfig(
            window_size=15,
            delta_steady_deg=3.0,  # 放宽以适应斜坡震荡
            delta_collapse_deg=15.0,  # 提高以避免暂态误判
            angle_variance_threshold_deg=1.5625,  # 有界震荡判定，2σ=±2.5°
            angular_velocity_variance_threshold_deg=2.0,  # 角速度方差阈值，暂态判定
            trend_threshold_deg=8.0,  # 趋势性偏离判定
            trend_stable_threshold_deg=2.0,  # 趋势平稳判定
            mean_shift_threshold_deg=2.5,  # 均值偏移阈值，考虑2度自然波动
            velocity_bias_threshold_deg=3.0,  # 速度零偏置阈值
            steady_sustain_steps=3,  # 稳态持续步数
            safe_range_deg=(-30.0, 30.0),  # 放宽角度范围
        ),
        "mapdn": TransientDetectorConfig(
            window_size=10,
            delta_steady_deg=0.005 * 57.3,  # 0.005 pu 转度数
            delta_collapse_deg=0.025 * 57.3,
            angle_variance_threshold_deg=0.01 * 57.3 * 57.3,  # 方差阈值
            trend_threshold_deg=0.02 * 57.3,  # 趋势阈值
            safe_range_deg=(-2.87, 2.87),  # ±0.05 pu
        ),
        # 其他环境可以后续添加
    }
    return configs.get(env_name, configs["multiwalker"])
