"""
MAPDN Transient Curriculum Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
启用 Override 配置以注入课程学习逻辑（支持 Outage）。
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig

from .overrides import MapdnTransientCurriculumOverrideConfig


class TrainEntrypoint(BaseTrainEntrypoint):
    """MAPDN 暂态课程学习训练入口"""

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig | None = None,
    ):
        # 启用 Override 配置（必须在 super().__init__ 之前）
        override_cfg = MapdnTransientCurriculumOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class EvalEntrypoint(BaseEvalEntrypoint):
    """MAPDN 暂态课程学习评估入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = MapdnTransientCurriculumOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """MAPDN 暂态课程学习渲染入口"""

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = MapdnTransientCurriculumOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)
