"""
W/O Disturb Obs 环境 Override 模块

提供环境接口的 override 配置。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .custom_interface import WoDisturbObsEnvInterface
from .mw_wo_disturb_env import MultiWalkerEnv, BipedalWalker, RewardMode


class WoDisturbObsOverrideConfig(OverrideConfig):
    """
    W/O Disturb Obs 环境 Override 配置

    注册自定义组件以替换框架默认实现。
    """

    def configure(self) -> None:
        """配置 override：注册自定义环境接口"""
        # ════════════════════════════════════════════════════════════════
        # 注册自定义环境接口（使用精简观测的 MultiWalkerEnv）
        # ════════════════════════════════════════════════════════════════
        self.register(MultiWalkerEnvInterface, WoDisturbObsEnvInterface)

        # ════════════════════════════════════════════════════════════════
        # Playbook 复用 continuous 的配置（课程学习逻辑相同）
        # ════════════════════════════════════════════════════════════════
        from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY
        from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_curriculum_playbook import (
            ContinuousCurriculumPlaybook,
        )
        from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_grid_playbook import (
            ContinuousGridPlaybook,
        )

        PLAYBOOK_REGISTRY["custom.continuous.curriculum"] = ContinuousCurriculumPlaybook
        PLAYBOOK_REGISTRY["custom.continuous.grid"] = ContinuousGridPlaybook


__all__ = [
    # Override 配置
    "WoDisturbObsOverrideConfig",
    "WoDisturbObsEnvInterface",
    # 环境
    "MultiWalkerEnv",
    "BipedalWalker",
    "RewardMode",
]
