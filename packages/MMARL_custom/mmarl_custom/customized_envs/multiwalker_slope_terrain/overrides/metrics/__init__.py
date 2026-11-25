"""
斜坡地形环境 Metric 模块

提供暂态阶段判定 Metric，注册到 METRIC_REGISTRY。
"""

from mmarl.framework.core.env.plugins.core.metrics import METRIC_REGISTRY
from .slope_transient_phase_metric import SlopeTransientPhaseMetric
from .slope_phase_detectors_metrics import (
    SlopePhaseTransientMetric,
    SlopePhaseTrendMetric,
    SlopePhaseEnergyMetric,
    SlopePhaseVelocityMetric,
    SlopePhaseCombinedMetric,
)

# ════════════════════════════════════════════════════════════════
# 【注册 Metric】
# ════════════════════════════════════════════════════════════════

# 注册到相同的 impl_id，覆盖 transient 的注册（仅在 slope 运行时生效）
METRIC_REGISTRY["multiwalker.transient_phase"] = SlopeTransientPhaseMetric

# 注册新的 phase detector metrics
METRIC_REGISTRY["multiwalker.phase_transient"] = SlopePhaseTransientMetric
METRIC_REGISTRY["multiwalker.phase_trend"] = SlopePhaseTrendMetric
METRIC_REGISTRY["multiwalker.phase_energy"] = SlopePhaseEnergyMetric
METRIC_REGISTRY["multiwalker.phase_velocity"] = SlopePhaseVelocityMetric
METRIC_REGISTRY["multiwalker.phase_combined"] = SlopePhaseCombinedMetric

__all__ = [
    "SlopeTransientPhaseMetric",
    "SlopePhaseTransientMetric",
    "SlopePhaseTrendMetric",
    "SlopePhaseEnergyMetric",
    "SlopePhaseVelocityMetric",
    "SlopePhaseCombinedMetric",
]
