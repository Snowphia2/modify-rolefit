"""
Overcooked Transient Override 配置

注册自定义组件以注入订单激增和课程学习逻辑。
"""

from mmarl.framework.core.override import OverrideConfig
from mmarl.framework.envs.overcooked.harl.overcooked_interface import (
    OvercookedEnvInterface,
)
from mmarl.framework.core.env.playbooks import PLAYBOOK_REGISTRY

from .interface import OvercookedTransientInterface
from .order_surge_event import OrderSurgeEvent, OrderSurgeParams
from .order_surge_playbook import (
    OrderSurgePlaybook,
    OrderSurgePlaybookParams,
)
from .overcooked_curriculum_playbook import (
    OvercookedCurriculumPlaybook,
    OvercookedCurriculumParams,
    OvercookedStageParams,
    OvercookedEventType,
)


class OvercookedTransientOverrideConfig(OverrideConfig):
    """
    Overcooked Transient Override 配置

    注册 OvercookedTransientInterface 以替换默认的 OvercookedEnvInterface。
    """

    def configure(self) -> None:
        self.register(OvercookedEnvInterface, OvercookedTransientInterface)


# ════════════════════════════════════════════════════════════════
# 【注册 Overcooked Transient Playbooks】
# ════════════════════════════════════════════════════════════════

PLAYBOOK_REGISTRY["custom.overcooked.order_surge"] = OrderSurgePlaybook
PLAYBOOK_REGISTRY["custom.overcooked.curriculum"] = OvercookedCurriculumPlaybook


__all__ = [
    "OvercookedTransientOverrideConfig",
    "OvercookedTransientInterface",
    "OrderSurgeEvent",
    "OrderSurgeParams",
    "OrderSurgePlaybook",
    "OrderSurgePlaybookParams",
    "OvercookedCurriculumPlaybook",
    "OvercookedCurriculumParams",
    "OvercookedStageParams",
    "OvercookedEventType",
]
