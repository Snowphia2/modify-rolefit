"""
Overcooked Transient Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
"""

from mmarl.framework.core.train_entrypoint import BaseTrainEntrypoint
from mmarl.framework.core.eval_entrypoint import BaseEvalEntrypoint
from mmarl.framework.core.render_entrypoint import BaseRenderEntrypoint
from mmarl.framework.core.configs import ExperimentConfig, CheckpointConfig


class TrainEntrypoint(BaseTrainEntrypoint):
    """Overcooked Transient 训练入口"""
    
    def __init__(self, experiment: ExperimentConfig):
        super().__init__(experiment)


class EvalEntrypoint(BaseEvalEntrypoint):
    """Overcooked Transient 评估入口"""
    
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """Overcooked Transient 渲染入口"""
    
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)
