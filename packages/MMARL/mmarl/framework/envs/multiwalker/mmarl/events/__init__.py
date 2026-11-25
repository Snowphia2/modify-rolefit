"""
MultiWalker 环境事件类

每个 event 是一个独立的文件，继承自 BaseEvent 或 MultiWalkerBaseEvent。
"""

from mmarl.framework.core.env.plugins.core.events import EVENT_REGISTRY
from mmarl.framework.envs.multiwalker.mmarl.events.base_event import (
    MultiWalkerBaseEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.speed_change_event import (
    SpeedChangeEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.friction_change_event import (
    FrictionChangeEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.package_mass_change_event import (
    PackageMassChangeEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.walker_paralyze_event import (
    WalkerParalyzeEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.params import (
    SpeedChangeParams,
    FrictionChangeParams,
    PackageMassChangeParams,
    WalkerParalyzeParams,
)

# ==============================================
# 【注册 MultiWalker Events】
# ==============================================

EVENT_REGISTRY["multiwalker.friction_change"] = FrictionChangeEvent
EVENT_REGISTRY["multiwalker.speed_change"] = SpeedChangeEvent
EVENT_REGISTRY["multiwalker.package_mass_change"] = PackageMassChangeEvent
EVENT_REGISTRY["multiwalker.walker_paralyze"] = WalkerParalyzeEvent

__all__ = [
    "MultiWalkerBaseEvent",
    "SpeedChangeEvent",
    "FrictionChangeEvent",
    "PackageMassChangeEvent",
    "WalkerParalyzeEvent",
    "SpeedChangeParams",
    "FrictionChangeParams",
    "PackageMassChangeParams",
    "WalkerParalyzeParams",
]

