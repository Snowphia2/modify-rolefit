"""
摩擦变化事件

在指定步数时改变地面摩擦系数。
"""

from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.multiwalker.mmarl.events.base_event import (
    MultiWalkerBaseEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.params import (
    FrictionChangeParams,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


class FrictionChangeEvent(MultiWalkerBaseEvent):
    """
    摩擦变化事件

    在指定步数时改变地面摩擦系数。
    """

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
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
        step 后检查是否需要改变摩擦

        :param env: MultiWalker 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(FrictionChangeParams, self.params)
        current_step = ctx.get("step", 0)
        if current_step == p.trigger_step:
            # 修改地面摩擦系数
            # env 类型为 MMARLMultiWalkerEnv，无需空值检查
            root_env = env.root_env
            if hasattr(root_env, "world") and root_env.world is not None:
                # 遍历所有地面 fixture，修改摩擦系数
                if root_env.terrain is not None:
                    for terrain in root_env.terrain:
                        if hasattr(terrain, "fixtures"):
                            for fixture in terrain.fixtures:
                                if hasattr(fixture, "friction"):
                                    fixture.friction = p.new_friction
