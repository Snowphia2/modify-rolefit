"""
MultiWalker 暂态奖励环境 Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig

from .overrides import TransientRewardOverrideConfig

# ════════════════════════════════════════════════════════════════
# 【关键】导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    MultiWalker 暂态奖励环境训练入口
    
    启用 Override 配置，使用阶段化动态奖励。
    """

    def __init__(self, experiment: ExperimentConfig):
        # 启用 Override 配置（必须在 super().__init__ 之前）
        override_cfg = TransientRewardOverrideConfig()
        override_cfg.configure()
        
        super().__init__(experiment)


class EvalEntrypoint(BaseEvalEntrypoint):
    """
    MultiWalker 暂态奖励环境评估入口
    
    启用 Override 配置，使用阶段化动态奖励。
    """

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        # 启用 Override 配置
        override_cfg = TransientRewardOverrideConfig()
        override_cfg.configure()
        
        super().__init__(experiment, checkpoint)


class RenderEntrypoint(BaseRenderEntrypoint):
    """
    MultiWalker 暂态奖励环境渲染入口
    
    启用 Override 配置，使用阶段化动态奖励。
    """

    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        # 启用 Override 配置
        override_cfg = TransientRewardOverrideConfig()
        override_cfg.configure()
        
        super().__init__(experiment, checkpoint)

