"""
MAPDN 事件系统

提供 MAPDN 环境的事件实现。
"""

from mmarl.framework.core.env.plugins.core.events import EVENT_REGISTRY
from mmarl.framework.envs.mapdn.mmarl.events.base_event import MapdnBaseEvent
from mmarl.framework.envs.mapdn.mmarl.events.load_add_event import LoadAddEvent
from mmarl.framework.envs.mapdn.mmarl.events.load_multiply_event import LoadMultiplyEvent
from mmarl.framework.envs.mapdn.mmarl.events.load_change_event import (
    LoadChangeEvent,
)
from mmarl.framework.envs.mapdn.mmarl.events.agent_outage_event import (
    AgentOutageEvent,
)
from mmarl.framework.envs.mapdn.mmarl.events.params import (
    LoadAddParams,
    LoadMultiplyParams,
    LoadChangeParams,
    AgentOutageParams,
)

# ==============================================
# 【注册 MAPDN Events】
# ==============================================

EVENT_REGISTRY["mapdn.load_add"] = LoadAddEvent
EVENT_REGISTRY["mapdn.load_multiply"] = LoadMultiplyEvent
EVENT_REGISTRY["mapdn.load_change"] = LoadChangeEvent
EVENT_REGISTRY["mapdn.agent_outage"] = AgentOutageEvent

__all__ = [
    "MapdnBaseEvent",
    "LoadAddEvent",
    "LoadMultiplyEvent",
    "LoadChangeEvent",
    "AgentOutageEvent",
    "LoadAddParams",
    "LoadMultiplyParams",
    "LoadChangeParams",
    "AgentOutageParams",
]

