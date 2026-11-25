"""
MultiWalker 暂态 Baseline 环境

使用原始 31 维观测 + Curriculum Learning（课程学习）。
复用 transient 的 playbook 和 override 组件。

关键差异：
- baseline_compatible_obs = True（使用原始 31 维观测，而非 38 维扩展观测）
- 其他配置与 transient 保持一致（Curriculum Learning、事件系统等）
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import (
    TransientBaselineEnvConfig,
    TransientBaselineRunConfig,
)


class MultiWalkerTransientBaselineEnv(BaseCustomizedEnv):
    """
    MultiWalker 暂态 Baseline 定制环境

    特点：
    - 原始 31 维观测（baseline_compatible_obs=True）
    - 课程学习（复用 transient 的 CurriculumPlaybook）
    - 分阶段引入扰动（PackageWeightChange、WalkerOutage）
    """

    default_config_cls = TransientBaselineEnvConfig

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
    "MultiWalkerTransientBaselineEnv",
    "TransientBaselineEnvConfig",
    "TransientBaselineRunConfig",
]

