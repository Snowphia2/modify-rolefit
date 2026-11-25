"""
MAPDN Curriculum W/O Transient Obs Override 配置

注册自定义 Interface 以注入精简观测逻辑（去掉 voltage 和 dv）。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.mapdn.harl.mapdn_interface import MapdnEnvInterface
from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

from .interface import MapdnWoTransientObsInterface

# 导入 Playbook（复用 mapdn_transient_curriculum 的 Playbook）
from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides import (
    MapdnCurriculumPlaybook,
    MapdnCurriculumParams,
    MapdnStageParams,
    MapdnEventType,
)


class MapdnWoTransientObsOverrideConfig(OverrideConfig):
    """
    MAPDN W/O Transient Obs Override 配置

    注册 MapdnWoTransientObsInterface 以替换默认的 MapdnEnvInterface。
    """

    def configure(self) -> None:
        self.register(MapdnEnvInterface, MapdnWoTransientObsInterface)


# ════════════════════════════════════════════════════════════════
# 【注册 MAPDN Curriculum Playbook】
# ════════════════════════════════════════════════════════════════

PLAYBOOK_REGISTRY["custom.mapdn.curriculum"] = MapdnCurriculumPlaybook


__all__ = [
    "MapdnWoTransientObsOverrideConfig",
    "MapdnWoTransientObsInterface",
]
