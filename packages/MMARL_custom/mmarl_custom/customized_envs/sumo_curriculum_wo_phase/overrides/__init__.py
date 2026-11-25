"""
SUMO Curriculum W/O Phase Override 配置

注册自定义 Interface 以注入精简观测逻辑（去掉 phase）。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.sumo.harl.sumo_interface import SumoEnvInterface
from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

from .interface import SumoWoPhaseInterface

# 导入 Playbook（复用 sumo_transient 的 Playbook）
from mmarl_custom.customized_envs.sumo_transient.overrides import (
    SumoCurriculumPlaybook,
    SumoCurriculumParams,
    SumoStageParams,
    SumoEventType,
)


class SumoWoPhaseOverrideConfig(OverrideConfig):
    """
    SUMO W/O Phase Override 配置

    注册 SumoWoPhaseInterface 以替换默认的 SumoEnvInterface。
    """

    def configure(self) -> None:
        self.register(SumoEnvInterface, SumoWoPhaseInterface)


# ════════════════════════════════════════════════════════════════
# 【注册 SUMO Curriculum Playbook】
# ════════════════════════════════════════════════════════════════

PLAYBOOK_REGISTRY["custom.sumo.curriculum"] = SumoCurriculumPlaybook


__all__ = [
    "SumoWoPhaseOverrideConfig",
    "SumoWoPhaseInterface",
]
