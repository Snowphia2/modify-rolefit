"""
斜坡地形环境 Override 模块

提供环境接口和 Playbook 的 override 配置。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .custom_interface import SlopeTerrainEnvInterface
from .slope_env import NoOutageBipedalWalker, NoOutageMultiWalkerEnv
from .slope_curriculum_playbook import (
    SlopeCurriculumPlaybook,
    SlopeCurriculumParams,
    SlopeStageParams,
)
from .slope_grid_playbook import (
    SlopeTerrainGridPlaybook,
    SlopeTerrainGridParams,
)


class SlopeTerrainOverrideConfig(OverrideConfig):
    """
    斜坡地形环境 Override 配置

    注册自定义组件以替换框架默认实现。
    """

    def configure(self) -> None:
        """配置 override：注册自定义环境接口和 Playbook"""
        # ════════════════════════════════════════════════════════════════
        # 注册自定义环境接口（无 Outage Observation）
        # ════════════════════════════════════════════════════════════════
        self.register(MultiWalkerEnvInterface, SlopeTerrainEnvInterface)

        # ════════════════════════════════════════════════════════════════
        # 注册 Playbook
        # ════════════════════════════════════════════════════════════════
        from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

        PLAYBOOK_REGISTRY["custom.slope_terrain.curriculum"] = SlopeCurriculumPlaybook
        PLAYBOOK_REGISTRY["custom.slope_terrain.grid"] = SlopeTerrainGridPlaybook


__all__ = [
    # Override 配置
    "SlopeTerrainOverrideConfig",
    # Curriculum Playbook
    "SlopeCurriculumPlaybook",
    "SlopeCurriculumParams",
    "SlopeStageParams",
    # Grid Playbook
    "SlopeTerrainGridPlaybook",
    "SlopeTerrainGridParams",
    # No Outage Env
    "NoOutageMultiWalkerEnv",
    "NoOutageBipedalWalker",
]
