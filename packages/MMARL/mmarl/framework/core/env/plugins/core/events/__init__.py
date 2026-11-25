"""
Event 相关抽象

导出 BaseEvent、EventSpec、EVENT_REGISTRY 和参数配置基类。
"""

from mmarl.framework.core.env.plugins.core.events.base_event import (
    BaseEvent,
    EventSpec,
    EVENT_REGISTRY,
    BaseEventParams,
)

__all__ = ["BaseEvent", "EventSpec", "EVENT_REGISTRY", "BaseEventParams"]
