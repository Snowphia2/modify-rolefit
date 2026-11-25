"""
MultiWalker 暂态 Baseline 环境入口点

复用 transient 的 Override 配置，使用原始 31 维观测。
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig

# ════════════════════════════════════════════════════════════════
# 复用 transient 的 Override 配置
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides import (
    TransientEnvOverrideConfig,
)


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    训练入口点

    复用 transient 的 Override 配置（CurriculumPlaybook + TransientEnvInterface）。
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig | None = None,
    ):
        # 复用 transient 的 override（注册 playbook 和自定义 interface）
        TransientEnvOverrideConfig().configure()
        super().__init__(experiment, checkpoint)


class EvalEntrypoint(BaseEvalEntrypoint):
    """
    评估入口点

    复用 transient 的 Override 配置。
    """

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        TransientEnvOverrideConfig().configure()
        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """
    渲染入口点

    复用 transient 的 Override 配置。
    """

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        TransientEnvOverrideConfig().configure()
        super().__init__(experiment, checkpoint)

