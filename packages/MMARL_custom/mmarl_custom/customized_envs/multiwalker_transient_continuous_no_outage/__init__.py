"""
MultiWalker 无 Outage 连续暂态环境

核心特性：
- 无 Outage 扰动：仅 Weight 扰动
- 分阶段 Weight 课程学习：Small (0.1~1.0) + Large (1.0~3.0)
- 30 组评估参数网格：0.1~3.0
- 无 Outage Observation：35 维（不含 outage one-hot）
- 默认 terrain_roughness=0.2

消融实验配置：
- pettingzoo_original + baseline_compatible_obs=True
- pettingzoo_original + baseline_compatible_obs=False
- phase_reward + baseline_compatible_obs=False
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import (
    NoOutageContinuousEnvConfig,
    NoOutageContinuousRunConfig,
)

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)


class MultiWalkerTransientContinuousNoOutageEnv(BaseCustomizedEnv):
    """
    MultiWalker 无 Outage 连续暂态定制环境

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
    default_config_cls = NoOutageContinuousRunConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint
        from mmarl.framework.core.runtime.entrypoints.sweep import BaseSweepEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
            sweep=BaseSweepEntrypoint,
        )


__all__ = [
    "MultiWalkerTransientContinuousNoOutageEnv",
    "NoOutageContinuousEnvConfig",
    "NoOutageContinuousRunConfig",
]
