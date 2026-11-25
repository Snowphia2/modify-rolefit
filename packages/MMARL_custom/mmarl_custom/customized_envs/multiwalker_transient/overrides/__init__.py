"""
暂态环境 Override 模块

提供环境接口、事件、指标和判定器的 override 配置。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from .custom_interface import TransientEnvInterface
from .curriculum_playbook import (
    CurriculumPlaybook,
    CurriculumPlaybookParams,
    CurriculumStageParams,
    WeightScale,
    OutageScale,
)
from .transient_grid_playbook import (
    TransientGridPlaybook,
    TransientGridParams,
)


class TransientEnvOverrideConfig(OverrideConfig):
    """
    Transient 环境 Override 配置
    
    注册自定义组件以替换框架默认实现。
    """
    
    def configure(self) -> None:
        """配置 override：注册自定义环境接口和课程学习 Playbook"""
        # 注册自定义环境接口
        self.register(MultiWalkerEnvInterface, TransientEnvInterface)
        
        # ════════════════════════════════════════════════════════════════
        # 注册课程学习 Playbook（通过 impl_id）
        # ════════════════════════════════════════════════════════════════
        from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY
        
        PLAYBOOK_REGISTRY["custom.transient.curriculum"] = CurriculumPlaybook
        PLAYBOOK_REGISTRY["custom.transient.grid"] = TransientGridPlaybook

__all__ = [
    "TransientEnvOverrideConfig",
    "TransientEnvInterface",
    "CurriculumPlaybook",
    "CurriculumPlaybookParams",
    "CurriculumStageParams",
    "WeightScale",
    "OutageScale",
    "TransientGridPlaybook",
    "TransientGridParams",
]

