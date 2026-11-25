"""
MultiWalker Event 参数配置

为每个 Event 定义对应的 Params dataclass，提供类型安全和序列化支持。
"""

from dataclasses import dataclass
from mmarl.framework.core.env.plugins.core.events import BaseEventParams


@dataclass
class SpeedChangeParams(BaseEventParams):
    """速度变化事件参数"""
    trigger_step: int
    new_target_v: float


@dataclass
class FrictionChangeParams(BaseEventParams):
    """摩擦变化事件参数"""
    trigger_step: int
    new_friction: float


@dataclass
class PackageMassChangeParams(BaseEventParams):
    """包裹质量变化事件参数"""
    trigger_step: int
    new_mass: float


@dataclass
class WalkerParalyzeParams(BaseEventParams):
    """Walker 瘫痪事件参数"""
    trigger_step: int
    walker_idx: int




