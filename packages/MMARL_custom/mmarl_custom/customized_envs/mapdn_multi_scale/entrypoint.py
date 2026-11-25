"""
MAPDN Multi-Scale Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
完全复用 mapdn_transient_curriculum 的 Override 配置。
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig

from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides import (
    MapdnTransientCurriculumOverrideConfig,
)


class TrainEntrypoint(BaseTrainEntrypoint):
    """MAPDN Multi-Scale 训练入口"""

    def __init__(self, experiment: ExperimentConfig):
        # 启用 Override 配置（必须在 super().__init__ 之前）
        override_cfg = MapdnTransientCurriculumOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment)


class EvalEntrypoint(BaseEvalEntrypoint):
    """MAPDN Multi-Scale 评估入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = MapdnTransientCurriculumOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """MAPDN Multi-Scale 渲染入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = MapdnTransientCurriculumOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)
