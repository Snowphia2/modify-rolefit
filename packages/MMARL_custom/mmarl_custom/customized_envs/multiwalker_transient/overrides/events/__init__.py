"""
暂态环境 Event 模块

提供包裹重量变化和 Walker Outage 事件。
"""

from .package_weight_change_event import (
    PackageWeightChangeEvent,
    PackageWeightChangeParams,
)
from .walker_outage_event import (
    WalkerOutageEvent,
    WalkerOutageParams,
)

__all__ = [
    "PackageWeightChangeEvent",
    "PackageWeightChangeParams",
    "WalkerOutageEvent",
    "WalkerOutageParams",
]

