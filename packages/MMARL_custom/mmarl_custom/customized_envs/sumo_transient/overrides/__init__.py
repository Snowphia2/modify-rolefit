"""
SUMO Transient Override 配置

注册自定义组件以注入暂态逻辑。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.sumo.harl.sumo_interface import SumoEnvInterface
from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

from .interface import SumoTransientInterface
from .sumo_curriculum_playbook import (
    SumoCurriculumPlaybook,
    SumoCurriculumParams,
    SumoStageParams,
    SumoEventType,
)
from .sumo_grid_playbook import (
    SumoGridPlaybook,
    SumoGridParams,
    SumoGridEntry,
    SumoParameterGrid,
    DisturbanceWindow,
)


class SumoTransientOverrideConfig(OverrideConfig):
    """
    SUMO Transient Override 配置

    注册 SumoTransientInterface 以替换默认的 SumoEnvInterface。
    """

    def configure(self) -> None:
        self.register(SumoEnvInterface, SumoTransientInterface)


# ════════════════════════════════════════════════════════════════
# 【注册 SUMO Transient Playbooks】
# ════════════════════════════════════════════════════════════════

PLAYBOOK_REGISTRY["custom.sumo.curriculum"] = SumoCurriculumPlaybook
PLAYBOOK_REGISTRY["custom.sumo.grid"] = SumoGridPlaybook


__all__ = [
    "SumoTransientOverrideConfig",
    "SumoTransientInterface",
    "SumoCurriculumPlaybook",
    "SumoCurriculumParams",
    "SumoStageParams",
    "SumoEventType",
    "SumoGridPlaybook",
    "SumoGridParams",
    "SumoGridEntry",
    "SumoParameterGrid",
    "DisturbanceWindow",
]
