"""
包裹重量变化事件

在指定步数时改变包裹质量。
"""

from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.multiwalker.mmarl.events.base_event import (
    MultiWalkerBaseEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.params import BaseEventParams
from dataclasses import dataclass

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


@dataclass
class PackageWeightChangeParams(BaseEventParams):
    """包裹重量变化事件参数"""
    
    trigger_step: int
    new_weight_ratio: float  # 相对于初始值的倍数（如 1.5 表示增加 50%）


class PackageWeightChangeEvent(MultiWalkerBaseEvent):
    """
    包裹重量变化事件
    
    在指定步数时改变包裹质量。
    """

    def on_reset(
        self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]
    ) -> None:
        """重置时不做任何操作"""
        pass

    def before_step(
        self,
        env: "MMARLMultiWalkerEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 前不做任何操作"""
        pass

    def after_step(
        self,
        env: "MMARLMultiWalkerEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 后检查是否需要改变包裹质量
        
        :param env: MultiWalker 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(PackageWeightChangeParams, self.params)
        current_step = ctx.get("step", 0)
        
        if current_step == p.trigger_step:
            root_env = env.root_env
            
            # 更新状态变量（用于 observation）
            from ..mw_transient_env import MultiWalkerEnv
            
            if isinstance(root_env, MultiWalkerEnv):
                root_env.package_weight = p.new_weight_ratio  # type: ignore[attr-defined]
            
            # 更新物理质量（直接修改 package.mass）
            if root_env.package is not None:
                DEFAULT_PACKAGE_MASS = 4.57
                root_env.package.mass = DEFAULT_PACKAGE_MASS * p.new_weight_ratio

