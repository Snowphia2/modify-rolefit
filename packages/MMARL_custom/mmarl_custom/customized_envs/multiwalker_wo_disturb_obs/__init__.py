"""
MultiWalker W/O Disturb Obs 环境

核心特性：
- 保留：零一二阶观测（vel/acc/phase）、phase-reward、课程学习
- 去掉：weight obs、outage one-hot obs

观测维度：34 维（31 原始 + 3 vel/acc/phase）

消融实验配置：
- phase_reward + 精简扩展 obs (w/o disturb)
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import WoDisturbObsEnvConfig, WoDisturbObsRunConfig

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)


class MultiWalkerWoDisturbObsEnv(BaseCustomizedEnv):
    """
    MultiWalker W/O Disturb Obs 定制环境

    支持精简扩展观测：
    - 保留：零一二阶观测（vel/acc/phase）
    - 去掉：weight obs、outage one-hot obs

    使用方式：
        # 训练（默认使用 phase_reward + 精简观测）
        uv run -m ... mode=train
    """

    # 类属性：直接指定配置类
    default_config_cls = WoDisturbObsRunConfig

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
    "MultiWalkerWoDisturbObsEnv",
    "WoDisturbObsEnvConfig",
    "WoDisturbObsRunConfig",
]
