"""
MAPDN Transient Override 配置

注册自定义组件以注入暂态逻辑。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.mapdn.harl.mapdn_interface import MapdnEnvInterface
from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

from .interface import MapdnTransientInterface
from .load_add_grid_playbook import (
    LoadAddGridPlaybook,
    LoadAddGridParams,
    DisturbanceWindow,
)
from .mapdn_curriculum_playbook import (
    MapdnCurriculumPlaybook,
    MapdnCurriculumParams,
    MapdnStageParams,
    MapdnEventType,
)


class MapdnTransientOverrideConfig(OverrideConfig):
    """
    MAPDN Transient Override 配置

    注册 MapdnTransientInterface 以替换默认的 MapdnEnvInterface。
    """

    def configure(self) -> None:
        self.register(MapdnEnvInterface, MapdnTransientInterface)


# ════════════════════════════════════════════════════════════════
# 【注册 MAPDN Transient Playbooks】
# ════════════════════════════════════════════════════════════════

PLAYBOOK_REGISTRY["custom.mapdn.load_add_grid"] = LoadAddGridPlaybook
PLAYBOOK_REGISTRY["custom.mapdn.curriculum"] = MapdnCurriculumPlaybook


__all__ = [
    "MapdnTransientOverrideConfig",
    "MapdnTransientInterface",
    "LoadAddGridPlaybook",
    "LoadAddGridParams",
    "DisturbanceWindow",
    "MapdnCurriculumPlaybook",
    "MapdnCurriculumParams",
    "MapdnStageParams",
    "MapdnEventType",
]
