"""
MMARL 核心抽象层

导出所有核心抽象类和枚举：
- EnvId, AlgoId: 环境/算法标识符枚举
- BaseEnvConfig, BaseAlgoConfig, ExperimentConfig: 配置类
- MMARLEnvInterfaceBase: MMARL标准环境接口基类
- BaseMetric, MetricSpec: Metric 抽象
- BaseEvent, EventSpec: Event 抽象
- BasePlaybook, PlaybookSpec: Playbook 抽象
- BaseEntrypoint: Entrypoint 基类
"""

from mmarl.framework.core.env import (
    MMARLEnvInterfaceBase,
    MMARLEnvInterfaceWithPluginsBase,
    EnvId,
    BaseEvent,
    EventSpec,
    BasePlaybook,
    PlaybookSpec,
    BaseMetric,
    MetricSpec,
    METRIC_REGISTRY,
)
from mmarl.framework.core.configs.algo_id import AlgoId
from mmarl.framework.core.configs.configs import (
    BaseEnvConfig,
    BaseAlgoConfig,
    ExperimentConfig,
    WandbConfig,
    MetricDefinition,
    CheckpointConfig,
)
from mmarl.framework.core.runtime.entrypoints.base import BaseEntrypoint
from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.runtime.entrypoints.debug import BaseDebugEntrypoint
from mmarl.framework.core.runtime.plugins.optional.debug import (
    BaseDebugHandler,
    DebugStepContext,
    DebugEpisodeContext,
)
from mmarl.framework.core.env.plugins.core.overrides.override import (
    override_candidate,
    OverrideConfig,
    resolve_class,
    load_overrides,
)
from mmarl.framework.world_model import (
    RemoteStateWorldModel,
    WorldModelConfig,
    make_remote_state_target,
)

__all__ = [
    "MMARLEnvInterfaceBase",
    "MMARLEnvInterfaceWithPluginsBase",
    "EnvId",
    "AlgoId",
    "BaseEnvConfig",
    "BaseAlgoConfig",
    "ExperimentConfig",
    "WandbConfig",
    "MetricDefinition",
    "CheckpointConfig",
    "BaseMetric",
    "MetricSpec",
    "METRIC_REGISTRY",
    "BaseEvent",
    "EventSpec",
    "BasePlaybook",
    "PlaybookSpec",
    "BaseEntrypoint",
    "BaseTrainEntrypoint",
    "BaseEvalEntrypoint",
    "BaseRenderEntrypoint",
    "BaseDebugEntrypoint",
    # Debug 相关
    "BaseDebugHandler",
    "DebugStepContext",
    "DebugEpisodeContext",
    # Override 相关
    "override_candidate",
    "OverrideConfig",
    "resolve_class",
    "load_overrides",
    "RemoteStateWorldModel",
    "WorldModelConfig",
    "make_remote_state_target",
]
