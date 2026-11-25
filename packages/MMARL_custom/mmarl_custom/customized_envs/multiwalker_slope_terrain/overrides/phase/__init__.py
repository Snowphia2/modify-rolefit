"""
斜坡地形暂态判定模块

提供暂态判定器及其配置。
"""

from .config import TransientDetectorConfig, PhaseType, get_transient_config
from .detector import (
    CombinedSteadyDetector,
    EnergySteadyDetector,
    TransientDetector,
    TrendSteadyDetector,
    VelocityZeroBiasDetector,
)

__all__ = [
    "TransientDetectorConfig",
    "PhaseType",
    "get_transient_config",
    "TransientDetector",
    "TrendSteadyDetector",
    "EnergySteadyDetector",
    "VelocityZeroBiasDetector",
    "CombinedSteadyDetector",
]
