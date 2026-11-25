"""
暂态/稳态自适应框架核心组件

提供通用的暂态判定器和阶段化奖励整形器，
可用于 MultiWalker、MAPDN、SUMO、Overcooked 等环境。
"""

from .config import (
    PhaseType,
    TransientDetectorConfig,
    PhaseAdaptiveRewardConfig,
)
from .detector import TransientDetector
from .reward import PhaseAdaptiveRewardShaper

__all__ = [
    "PhaseType",
    "TransientDetectorConfig",
    "PhaseAdaptiveRewardConfig",
    "TransientDetector",
    "PhaseAdaptiveRewardShaper",
]
