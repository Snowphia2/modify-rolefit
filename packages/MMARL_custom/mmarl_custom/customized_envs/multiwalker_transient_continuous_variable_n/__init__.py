"""
MultiWalker 可变 Agent 数量连续暂态环境

核心特性：
- n_walkers 可配置（支持 n=2,5,6,7,8,9）
- Observation one-hot 编码维度自动适配 n_walkers
- 课程学习 Outage 阶段自动分配（固定 10M 步，平均分配给每个 walker）
- Eval Playbook outage_walker_indices 自动生成

使用方式：
    # 训练（n_walkers=5）
    uv run -m ... mode=train env_cfg.n_walkers=5

    # 评估（n_walkers=9）
    uv run -m ... mode=eval env_cfg.n_walkers=9 checkpoint.from_experiment=...
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import VariableNEnvConfig, VariableNRunConfig

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)


class MultiWalkerTransientContinuousVariableNEnv(BaseCustomizedEnv):
    """
    MultiWalker 可变 Agent 数量连续暂态定制环境

    支持通过 Hydra 配置 n_walkers，自动适配：
    - Observation 维度（outage one-hot 编码）
    - 课程学习 Outage 阶段分配
    - Eval Playbook 参数网格

    使用方式：
        # 训练（n_walkers=5）
        uv run -m ... mode=train env_cfg.n_walkers=5

        # 评估（n_walkers=9）
        uv run -m ... mode=eval env_cfg.n_walkers=9 checkpoint.from_experiment=...
    """

    # 类属性：直接指定配置类
    default_config_cls = VariableNRunConfig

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
    "MultiWalkerTransientContinuousVariableNEnv",
    "VariableNEnvConfig",
    "VariableNRunConfig",
]
