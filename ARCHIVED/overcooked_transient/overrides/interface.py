"""
Overcooked Transient Interface

继承 OvercookedEnvInterface，支持动态订单修改。
订单修改通过事件系统实现，此接口主要用于 override 注册。
"""

from typing import Any, TYPE_CHECKING

from mmarl.framework.core.override import override_candidate
from mmarl.framework.envs.overcooked.harl.overcooked_interface import (
    OvercookedEnvInterface,
)

if TYPE_CHECKING:
    pass


@override_candidate(OvercookedEnvInterface)
class OvercookedTransientInterface(OvercookedEnvInterface):
    """
    Overcooked Transient 接口

    继承 OvercookedEnvInterface，支持动态订单修改。
    订单修改通过 OrderSurgeEvent 实现，此接口主要用于 override 注册。
    """

    def __init__(self, cfg: Any):
        """
        初始化 Overcooked Transient 接口

        :param cfg: 环境配置对象
        """
        # 调用父类初始化
        super().__init__(cfg)
