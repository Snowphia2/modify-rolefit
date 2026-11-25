"""
暂态环境 Metric 模块

提供暂态阶段判定 Metric。
"""

from mmarl.framework.core.env.plugins.core.metrics import METRIC_REGISTRY
from .transient_phase_metric import TransientPhaseMetric

# ════════════════════════════════════════════════════════════════
# 【注册 Metric】
# ════════════════════════════════════════════════════════════════

METRIC_REGISTRY["multiwalker.transient_phase"] = TransientPhaseMetric

__all__ = [
    "TransientPhaseMetric",
]

