"""
MultiWalker 可变 Agent 数量连续暂态环境 Entrypoint 类

提供三个模式的 Entrypoint：train、eval、render
复用 multiwalker_transient_continuous 的 Override 配置。
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig

# ════════════════════════════════════════════════════════════════
# 复用 multiwalker_transient_continuous 的 Override 配置
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides import (
    ContinuousOverrideConfig,
)

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    可变 Agent 数量连续暂态环境训练入口

    启用 Override 配置，支持可变 n_walkers。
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
    可变 Agent 数量连续暂态环境评估入口

    启用 Override 配置，使用动态参数网格测试。
    参数网格大小：10 个权重 + n_walkers 个 outage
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
    可变 Agent 数量连续暂态环境渲染入口

    启用 Override 配置，支持双窗口扰动可视化。
    """

    def __init__(
        self, experiment: ExperimentConfig, checkpoint: CheckpointConfig
    ) -> None:
        # 启用 Override 配置
        override_cfg = ContinuousOverrideConfig()
        override_cfg.configure()

        super().__init__(experiment, checkpoint)


__all__ = ["TrainEntrypoint", "EvalEntrypoint", "RenderEntrypoint"]
