"""
暂态判定模块

提供跨环境通用的暂态判定器，基于震荡衰减和三阶导数稳定性。
"""

from .detector import TransientDetector, PhaseType
from .config import TransientDetectorConfig, get_transient_config

__all__ = [
    "TransientDetector",
    "TransientDetectorConfig",
    "PhaseType",
    "get_transient_config",
]

