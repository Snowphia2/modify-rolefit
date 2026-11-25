"""
MultiWalker 原版 Reward Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig

from .overrides import MWOriginalRewardOverrideConfig


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    MultiWalker 原版 Reward 训练入口

    启用 Override 配置，替换默认环境接口。
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig | None = None,
    ):
        # 启用 Override 配置（必须在 super().__init__ 之前）
        override_cfg = MWOriginalRewardOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class EvalEntrypoint(BaseEvalEntrypoint):
    """
    MultiWalker 原版 Reward 评估入口

    启用 Override 配置，替换默认环境接口。
    """

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        # 启用 Override 配置
        override_cfg = MWOriginalRewardOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """
    MultiWalker 原版 Reward 渲染入口

    启用 Override 配置，替换默认环境接口。
    """

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        # 启用 Override 配置
        override_cfg = MWOriginalRewardOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)
