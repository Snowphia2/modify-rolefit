"""
MAPDN Transient Curriculum Override 配置

注册自定义组件以注入课程学习逻辑（支持 Outage）。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl_custom.customized_envs.mapdn_transient.overrides.interface import (
    MapdnTransientInterface,
)
from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

# ════════════════════════════════════════════════════════════════
# 【重要】导入 mapdn_transient 的 override 模块，确保 eval 用的 Playbook 被注册
# MapdnTransientEvalEnvConfig 使用的 eval_playbook_specs 依赖这些注册
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.mapdn_transient.overrides import (
    LoadAddGridPlaybook,
    LoadAddGridParams,
    DisturbanceWindow,
)

from .interface import MapdnTransientCurriculumInterface
from .mapdn_curriculum_playbook import (
    MapdnCurriculumPlaybook,
    MapdnCurriculumParams,
    MapdnStageParams,
    MapdnEventType,
)
from .mapdn_grid_playbook import (
    MapdnGridPlaybook,
    MapdnGridParams,
    MapdnGridEntry,
)

from mmarl.framework.envs.mapdn.harl.mapdn_interface import MapdnEnvInterface


class MapdnTransientCurriculumOverrideConfig(OverrideConfig):
    """
    MAPDN Transient Curriculum Override 配置

    注册 MapdnTransientCurriculumInterface 以替换 MapdnTransientInterface。
    """

    def configure(self) -> None:
        self.register(MapdnEnvInterface, MapdnTransientCurriculumInterface)


# ════════════════════════════════════════════════════════════════
# 【注册 MAPDN Transient Curriculum Playbooks】
# ════════════════════════════════════════════════════════════════

PLAYBOOK_REGISTRY["custom.mapdn.curriculum"] = MapdnCurriculumPlaybook
PLAYBOOK_REGISTRY["custom.mapdn.mapdn_grid"] = MapdnGridPlaybook


__all__ = [
    "MapdnTransientCurriculumOverrideConfig",
    "MapdnTransientCurriculumInterface",
    "MapdnCurriculumPlaybook",
    "MapdnCurriculumParams",
    "MapdnStageParams",
    "MapdnEventType",
    "MapdnGridPlaybook",
    "MapdnGridParams",
    "MapdnGridEntry",
    # 从 mapdn_transient 继承的 Playbook（eval 用）
    "LoadAddGridPlaybook",
    "LoadAddGridParams",
    "DisturbanceWindow",
]
