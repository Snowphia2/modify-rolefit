"""
无 Outage 连续暂态环境 Override 模块

提供环境接口和 Playbook 的 override 配置。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .no_outage_env import NoOutageMultiWalkerEnv
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_curriculum_playbook import (
    ContinuousCurriculumPlaybook,
    ContinuousCurriculumParams,
    ContinuousStageParams,
    ContinuousEventType,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_grid_playbook import (
    ContinuousGridPlaybook,
    ContinuousGridParams,
    ContinuousGridEntry,
    DisturbanceWindow,
)


class NoOutageContinuousOverrideConfig(OverrideConfig):
    """
    无 Outage 连续暂态环境 Override 配置

    注册自定义组件以替换框架默认实现。
    """

    def configure(self) -> None:
        """配置 override：注册自定义环境接口和 Playbook"""
        # ════════════════════════════════════════════════════════════════
        # 注册自定义环境接口（无 Outage Observation）
        # ════════════════════════════════════════════════════════════════
        from .custom_interface import NoOutageContinuousEnvInterface

        self.register(MultiWalkerEnvInterface, NoOutageContinuousEnvInterface)

        # ════════════════════════════════════════════════════════════════
        # 注册 Playbook（复用 continuous 的 Playbook）
        # ════════════════════════════════════════════════════════════════
        from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

        PLAYBOOK_REGISTRY["custom.continuous.curriculum"] = ContinuousCurriculumPlaybook
        PLAYBOOK_REGISTRY["custom.continuous.grid"] = ContinuousGridPlaybook


__all__ = [
    # Override 配置
    "NoOutageContinuousOverrideConfig",
    # 环境
    "NoOutageMultiWalkerEnv",
    # Curriculum Playbook（复用）
    "ContinuousCurriculumPlaybook",
    "ContinuousCurriculumParams",
    "ContinuousStageParams",
    "ContinuousEventType",
    # Grid Playbook（复用）
    "ContinuousGridPlaybook",
    "ContinuousGridParams",
    "ContinuousGridEntry",
    "DisturbanceWindow",
]
