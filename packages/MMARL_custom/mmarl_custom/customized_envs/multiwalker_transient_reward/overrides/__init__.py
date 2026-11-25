"""
暂态奖励环境 Override 模块

提供环境接口和阶段化奖励的 override 配置。
复用 multiwalker_transient 的 Playbook 和 Metric。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .custom_interface import TransientRewardEnvInterface
from .reward import PhaseAdaptiveRewardConfig, PhaseAdaptiveRewardShaper

# 复用 multiwalker_transient 的 Playbook
from mmarl_custom.customized_envs.multiwalker_transient.overrides import (
    CurriculumPlaybook,
    CurriculumPlaybookParams,
    CurriculumStageParams,
    WeightScale,
    OutageScale,
    TransientGridPlaybook,
    TransientGridParams,
)


class TransientRewardOverrideConfig(OverrideConfig):
    """
    暂态奖励环境 Override 配置
    
    注册自定义组件以替换框架默认实现。
    """
    
    def configure(self) -> None:
        """配置 override：注册自定义环境接口和 Playbook"""
        # 注册自定义环境接口（带阶段化奖励）
        self.register(MultiWalkerEnvInterface, TransientRewardEnvInterface)
        
        # ════════════════════════════════════════════════════════════════
        # 注册 Playbook（复用 multiwalker_transient 的实现）
        # ════════════════════════════════════════════════════════════════
        from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY
        
        PLAYBOOK_REGISTRY["custom.transient.curriculum"] = CurriculumPlaybook
        PLAYBOOK_REGISTRY["custom.transient.grid"] = TransientGridPlaybook


__all__ = [
    "TransientRewardOverrideConfig",
    "TransientRewardEnvInterface",
    "PhaseAdaptiveRewardConfig",
    "PhaseAdaptiveRewardShaper",
    # 复用的 Playbook
    "CurriculumPlaybook",
    "CurriculumPlaybookParams",
    "CurriculumStageParams",
    "WeightScale",
    "OutageScale",
    "TransientGridPlaybook",
    "TransientGridParams",
]

