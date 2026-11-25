"""
SUMO Curriculum W/O Disturb Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
启用 Override 配置以注入精简观测逻辑（去掉 t_max 和 dt_max）。
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig

from .overrides import SumoWoDisturbOverrideConfig


class TrainEntrypoint(BaseTrainEntrypoint):
    """SUMO Curriculum W/O Disturb 训练入口"""

    def __init__(self, experiment: ExperimentConfig):
        # 启用 Override 配置（必须在 super().__init__ 之前）
        override_cfg = SumoWoDisturbOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment)


class EvalEntrypoint(BaseEvalEntrypoint):
    """SUMO Curriculum W/O Disturb 评估入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = SumoWoDisturbOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """SUMO Curriculum W/O Disturb 渲染入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = SumoWoDisturbOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)
