"""
MAPDN Event 参数配置

为每个 Event 定义对应的 Params dataclass，提供类型安全和序列化支持。
"""

from dataclasses import dataclass
from mmarl.framework.core.env.plugins.core.events import BaseEventParams
import warnings


@dataclass
class LoadAddParams(BaseEventParams):
    """负载加法事件参数"""

    trigger_step: int  # 触发步数
    add_value: float  # 负载增加值


@dataclass
class LoadMultiplyParams(BaseEventParams):
    """负载乘法事件参数"""

    trigger_step: int  # 触发步数
    multiplier: float  # 负载变化倍数


@dataclass
class LoadChangeParams(BaseEventParams):
    """
    负载变化事件参数（已废弃）

    请使用 LoadAddParams 或 LoadMultiplyParams 替代。
    """

    trigger_step: int  # 触发步数
    multiplier: float  # 负载变化倍数

    def __post_init__(self):
        warnings.warn(
            "LoadChangeParams 已废弃，请使用 LoadAddParams 或 LoadMultiplyParams 替代",
            DeprecationWarning,
            stacklevel=2,
        )


@dataclass
class AgentOutageParams(BaseEventParams):
    """Agent Outage 事件参数"""

    trigger_step: int  # 触发步数
    agent_idx: int  # Agent 索引（0-5）
    action_reduction: float  # 0.0-1.0，0 表示无影响，1 表示完全 outage
