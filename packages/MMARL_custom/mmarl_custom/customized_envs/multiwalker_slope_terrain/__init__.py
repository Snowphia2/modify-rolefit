"""
MultiWalker 斜坡地形环境

核心特性：
- 训练：角度课程学习（0-20M 平地，20M-30M 分阶段递增角度）
- 评估：30 rank 斜坡网格（0.5°-15°）
- Baseline：20M 步纯平地训练，无 event 评估
- 无 Outage Observation：35 维（不含 outage one-hot）
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import (
    SlopeTerrainRunConfig,
    SlopeBaselineRunConfig,
)

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY（slope 专用）
# ════════════════════════════════════════════════════════════════
from .overrides.metrics import (
    SlopeTransientPhaseMetric,  # noqa: F401
)


class MultiWalkerSlopeTerrainEnv(BaseCustomizedEnv):
    """
    MultiWalker 斜坡地形定制环境

    支持角度课程学习训练和斜坡网格评估。
    """

    # 类属性：直接指定配置类（默认使用角度课程学习配置）
    default_config_cls = SlopeTerrainRunConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import (
            TrainEntrypoint,
            EvalEntrypoint,
            RenderEntrypoint,
            DebugEntrypoint,
            DebugSessionEntrypoint,
        )

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
            debug=DebugEntrypoint,
            debug_session=DebugSessionEntrypoint,
        )


__all__ = [
    "MultiWalkerSlopeTerrainEnv",
    "SlopeTerrainRunConfig",
    "SlopeBaselineRunConfig",
]
