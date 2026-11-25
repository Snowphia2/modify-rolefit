"""
SUMO Events 模块

提供 SUMO 环境的 Event 实现。
"""

from mmarl.framework.core.env.plugins.core.events import EVENT_REGISTRY
from .base_event import SumoBaseEvent
from .lane_close_event import LaneCloseEvent
from .traffic_surge_event import TrafficSurgeEvent
from .continuous_traffic_surge_event import ContinuousTrafficSurgeEvent
from .params import LaneCloseParams, TrafficSurgeParams, ContinuousSurgeParams

# ════════════════════════════════════════════════════════════════
# 注册 Events
# ════════════════════════════════════════════════════════════════
EVENT_REGISTRY["sumo.lane_close"] = LaneCloseEvent
EVENT_REGISTRY["sumo.traffic_surge"] = TrafficSurgeEvent
EVENT_REGISTRY["sumo.continuous_surge"] = ContinuousTrafficSurgeEvent

__all__ = [
    "SumoBaseEvent",
    "LaneCloseEvent",
    "LaneCloseParams",
    "TrafficSurgeEvent",
    "TrafficSurgeParams",
    "ContinuousTrafficSurgeEvent",
    "ContinuousSurgeParams",
]
