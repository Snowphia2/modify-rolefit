"""
MultiWalker 连续暂态环境

核心特性：
- 连续权重尺度：0.2~2 替代离散 L/S/NL/NS
- 简化 Outage：固定 80% motor_reduction
- 双窗口扰动：200-700 和 1200-1700（eval/render 2000 步）
- 15 组测试参数：12 个连续权重 + 3 个 outage
- RewardMode 枚举：支持三种奖励模式消融实验

消融实验配置：
- pettingzoo_original + baseline_compatible_obs=True
- pettingzoo_original + baseline_compatible_obs=False
- phase_reward + baseline_compatible_obs=False
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import ContinuousEnvConfig, ContinuousRunConfig

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)


class MultiWalkerTransientContinuousEnv(BaseCustomizedEnv):
    """
    MultiWalker 连续暂态定制环境

    支持三种奖励模式：
    - pettingzoo_original: 最原始的 reward
    - stab_only_two_level: 增加角度奖励的版本
    - phase_reward: 阶段化动态奖励

    使用方式：
        # 训练（默认使用 phase_reward）
        uv run -m ... mode=train

        # 消融实验 1：原始 reward + 原始 obs
        uv run -m ... env_cfg.baseline_compatible_obs=true env_cfg.reward_mode=pettingzoo_original

        # 消融实验 2：原始 reward + 扩展 obs
        uv run -m ... env_cfg.baseline_compatible_obs=false env_cfg.reward_mode=pettingzoo_original

        # 消融实验 3：阶段化 reward + 扩展 obs
        uv run -m ... env_cfg.baseline_compatible_obs=false env_cfg.reward_mode=phase_reward
    """

    # 类属性：直接指定配置类
    default_config_cls = ContinuousRunConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import (
            TrainEntrypoint,
            EvalEntrypoint,
            RenderEntrypoint,
            DebugSessionEntrypoint,
        )
        from mmarl.framework.core.runtime.entrypoints.sweep import BaseSweepEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
            sweep=BaseSweepEntrypoint,
            debug_session=DebugSessionEntrypoint,
        )


__all__ = [
    "MultiWalkerTransientContinuousEnv",
    "ContinuousEnvConfig",
    "ContinuousRunConfig",
]

