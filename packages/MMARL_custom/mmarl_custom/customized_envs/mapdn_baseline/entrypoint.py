"""
MAPDN baseline Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig


class TrainEntrypoint(BaseTrainEntrypoint):
    """MAPDN baseline 训练入口"""

    def __init__(self, experiment: ExperimentConfig):
        super().__init__(experiment)


class EvalEntrypoint(BaseEvalEntrypoint):
    """MAPDN baseline 评估入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """MAPDN baseline 渲染入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)

