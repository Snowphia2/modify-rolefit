"""
MultiWalker 斜坡地形环境 Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.runtime.entrypoints.debug import BaseDebugEntrypoint
from mmarl.framework.core.runtime.entrypoints.debug_session import BaseDebugSessionEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig
from mmarl.framework.core.runtime.plugins.optional.debug import BaseDebugHandler
from mmarl.framework.core.configs.hydra_config import DebugSessionConfig

from .overrides import SlopeTerrainOverrideConfig

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY（slope 专用）
# ════════════════════════════════════════════════════════════════
from .overrides.metrics import (
    SlopeTransientPhaseMetric,  # noqa: F401
)


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    斜坡地形环境训练入口

    启用 Override 配置，支持角度课程学习。
    支持从 checkpoint 续训（可选）。
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig | None = None,
    ) -> None:
        # 启用 Override 配置（必须在 super().__init__ 之前）
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class EvalEntrypoint(BaseEvalEntrypoint):
    """
    斜坡地形环境评估入口

    启用 Override 配置，使用 30 rank 斜坡网格测试。
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig,
        is_eval_once: bool = False,
    ) -> None:
        # 启用 Override 配置
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint, is_eval_once=is_eval_once)


class RenderEntrypoint(BaseRenderEntrypoint):
    """
    斜坡地形环境渲染入口

    启用 Override 配置，支持斜坡地形可视化。
    """

    def __init__(
        self, experiment: ExperimentConfig, checkpoint: CheckpointConfig
    ) -> None:
        # 启用 Override 配置
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


class DebugEntrypoint(BaseDebugEntrypoint):
    """
    斜坡地形环境调试入口

    启用 Override 配置，支持调试模式。
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig,
        handler: BaseDebugHandler,
    ) -> None:
        # 启用 Override 配置
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint, handler)


class DebugSessionEntrypoint(BaseDebugSessionEntrypoint):
    """
    斜坡地形环境 DebugSession 入口

    启用 Override 配置，支持脚本化调试模式。
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig,
        debug_session_cfg: DebugSessionConfig,
    ) -> None:
        # 启用 Override 配置
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint, debug_session_cfg)


__all__ = [
    "TrainEntrypoint",
    "EvalEntrypoint",
    "RenderEntrypoint",
    "DebugEntrypoint",
    "DebugSessionEntrypoint",
]
