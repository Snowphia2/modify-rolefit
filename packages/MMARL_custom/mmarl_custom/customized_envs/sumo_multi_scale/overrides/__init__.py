"""
SUMO Multi-Scale Override 配置

完全复用 sumo_transient 的 Override 配置：
- SumoTransientOverrideConfig：注册 SumoTransientInterface
- SumoCurriculumPlaybook 和 SumoGridPlaybook：已注册在 sumo_transient
- 导出所有 Playbook 参数类供配置使用
"""

from mmarl_custom.customized_envs.sumo_transient.overrides import (
    SumoTransientOverrideConfig,
    SumoTransientInterface,
    # 导出所有 Playbook 参数类供配置使用
    SumoCurriculumParams,
    SumoStageParams,
    SumoEventType,
    SumoGridPlaybook,
    SumoGridParams,
    SumoGridEntry,
    SumoParameterGrid,
    DisturbanceWindow,
)

__all__ = [
    "SumoTransientOverrideConfig",
    "SumoTransientInterface",
    "SumoCurriculumParams",
    "SumoStageParams",
    "SumoEventType",
    "SumoGridPlaybook",
    "SumoGridParams",
    "SumoGridEntry",
    "SumoParameterGrid",
    "DisturbanceWindow",
]
