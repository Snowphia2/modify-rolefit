"""
SUMO Curriculum W/O Disturb Override 配置

注册自定义 Interface 以注入精简观测逻辑（去掉 t_max 和 dt_max）。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.sumo.harl.sumo_interface import SumoEnvInterface
from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

from .interface import SumoWoDisturbInterface

# 导入 Playbook（复用 sumo_transient 的 Playbook）
from mmarl_custom.customized_envs.sumo_transient.overrides import (
    SumoCurriculumPlaybook,
    SumoCurriculumParams,
    SumoStageParams,
    SumoEventType,
)


class SumoWoDisturbOverrideConfig(OverrideConfig):
    """
    SUMO W/O Disturb Override 配置

    注册 SumoWoDisturbInterface 以替换默认的 SumoEnvInterface。
    """

    def configure(self) -> None:
        self.register(SumoEnvInterface, SumoWoDisturbInterface)


# ════════════════════════════════════════════════════════════════
# 【注册 SUMO Curriculum Playbook】
# ════════════════════════════════════════════════════════════════

PLAYBOOK_REGISTRY["custom.sumo.curriculum"] = SumoCurriculumPlaybook


__all__ = [
    "SumoWoDisturbOverrideConfig",
    "SumoWoDisturbInterface",
]
