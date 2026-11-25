"""
MultiWalker 连续暂态环境 Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.runtime.entrypoints.debug_session import BaseDebugSessionEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig
from mmarl.framework.core.configs.hydra_config import DebugSessionConfig

from .overrides import ContinuousOverrideConfig

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    连续暂态环境训练入口

    启用 Override 配置，支持三种奖励模式。
    支持从 checkpoint 续训（可选）。
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig | None = None,
    ) -> None:
        # 启用 Override 配置（必须在 super().__init__ 之前）
        override_cfg = ContinuousOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class EvalEntrypoint(BaseEvalEntrypoint):
    """
    连续暂态环境评估入口

    启用 Override 配置，使用 15 组参数网格测试。
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig,
        is_eval_once: bool = False,
    ) -> None:
        # 启用 Override 配置
        override_cfg = ContinuousOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint, is_eval_once=is_eval_once)


class RenderEntrypoint(BaseRenderEntrypoint):
    """
    连续暂态环境渲染入口

    启用 Override 配置，支持双窗口扰动可视化。
    """

    def __init__(
        self, experiment: ExperimentConfig, checkpoint: CheckpointConfig
    ) -> None:
        # 启用 Override 配置
        override_cfg = ContinuousOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class DebugSessionEntrypoint(BaseDebugSessionEntrypoint):
    """
    连续暂态环境 DebugSession 入口

    启用 Override 配置，支持脚本化调试模式。
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig,
        debug_session_cfg: DebugSessionConfig,
    ) -> None:
        # 启用 Override 配置
        override_cfg = ContinuousOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint, debug_session_cfg)


__all__ = ["TrainEntrypoint", "EvalEntrypoint", "RenderEntrypoint", "DebugSessionEntrypoint"]

