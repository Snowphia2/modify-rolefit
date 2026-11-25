"""
连续暂态环境 Override 模块

提供环境接口和 Playbook 的 override 配置。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .continuous_curriculum_playbook import (
    ContinuousCurriculumPlaybook,
    ContinuousCurriculumParams,
    ContinuousEventType,
    ContinuousStageParams,
)
from .continuous_grid_playbook import (
    ContinuousGridEntry,
    ContinuousGridParams,
    ContinuousGridPlaybook,
    DisturbanceWindow,
)
from .custom_interface import ContinuousEnvInterface
from .fixed_window_outage_playbook import (
    FixedWindowOutageParams,
    FixedWindowOutagePlaybook,
)
from .mw_continuous_env import BipedalWalker, MultiWalkerEnv, RewardMode


class ContinuousOverrideConfig(OverrideConfig):
    """连续暂态环境 Override 配置。"""

    def configure(self) -> None:
        """配置 override：注册自定义环境接口和 Playbook。"""
        self.register(MultiWalkerEnvInterface, ContinuousEnvInterface)

        from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

        PLAYBOOK_REGISTRY["custom.continuous.curriculum"] = ContinuousCurriculumPlaybook
        PLAYBOOK_REGISTRY["custom.continuous.grid"] = ContinuousGridPlaybook
        PLAYBOOK_REGISTRY["custom.continuous.fixed_outage"] = FixedWindowOutagePlaybook


__all__ = [
    "ContinuousOverrideConfig",
    "ContinuousEnvInterface",
    "MultiWalkerEnv",
    "BipedalWalker",
    "RewardMode",
    "ContinuousCurriculumPlaybook",
    "ContinuousCurriculumParams",
    "ContinuousStageParams",
    "ContinuousEventType",
    "ContinuousGridPlaybook",
    "ContinuousGridParams",
    "ContinuousGridEntry",
    "DisturbanceWindow",
    "FixedWindowOutagePlaybook",
    "FixedWindowOutageParams",
]
