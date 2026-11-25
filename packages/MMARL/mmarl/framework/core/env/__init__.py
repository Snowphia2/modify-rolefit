"""
环境相关抽象

导出所有环境相关的抽象类和工具：
- MMARLEnvInterfaceBase: MMARL标准环境接口基类
- MMARLEnvInterfaceWithPluginsBase: 带 hook 功能的环境增强版（推荐使用）
- EnvId: 环境标识符枚举
- BaseEvent, EventSpec: Event 抽象
- BasePlaybook, PlaybookSpec: Playbook 抽象
- BaseMetric, MetricSpec: Metric 抽象
- BaseSummary, SummarySpec: Summary 抽象
"""

from mmarl.framework.core.env.interface_base import (
    MMARLEnvInterfaceBase,
    MMARLEnvInterfaceProtocol,
    StepReturnType,
    ResetReturnType,
    GeneralObsType,
    GeneralShareObservationType,
    GeneralActionType,
    ActionAvailableType,
    TypeAgentId,
)
from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.env.plugins.core.events import BaseEvent, EventSpec
from mmarl.framework.core.env.plugins.core.playbooks import (
    BasePlaybook,
    PlaybookSpec,
)
from mmarl.framework.core.env.plugins.core.metrics import (
    BaseMetric,
    MetricSpec,
    METRIC_REGISTRY,
)
from mmarl.framework.core.env.plugins.optional.summaries import (
    BaseSummary,
    SummarySpec,
)

__all__ = [
    "MMARLEnvInterfaceBase",
    "MMARLEnvInterfaceProtocol",
    "MMARLEnvInterfaceWithPluginsBase",
    "StepReturnType",
    "ResetReturnType",
    "GeneralObsType",
    "GeneralShareObservationType",
    "GeneralActionType",
    "ActionAvailableType",
    "TypeAgentId",
    "EnvId",
    "BaseEvent",
    "EventSpec",
    "BasePlaybook",
    "PlaybookSpec",
    "BaseMetric",
    "MetricSpec",
    "METRIC_REGISTRY",
    "BaseSummary",
    "SummarySpec",
]
