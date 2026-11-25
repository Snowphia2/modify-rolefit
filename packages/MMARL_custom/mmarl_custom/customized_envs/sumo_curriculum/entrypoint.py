"""
SUMO Curriculum Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
启用 Override 配置以注入暂态逻辑。
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig

from .overrides import SumoTransientOverrideConfig


class TrainEntrypoint(BaseTrainEntrypoint):
    """SUMO 课程学习训练入口"""

    def __init__(self, experiment: ExperimentConfig):
        # 启用 Override 配置（必须在 super().__init__ 之前）
        override_cfg = SumoTransientOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment)


class EvalEntrypoint(BaseEvalEntrypoint):
    """SUMO 课程学习评估入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = SumoTransientOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """SUMO 课程学习渲染入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = SumoTransientOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)
