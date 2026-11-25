"""
速度变化事件

在指定步数时改变目标速度（仅适用于 move scenario）。
"""

from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.multiwalker.mmarl.events.base_event import (
    MultiWalkerBaseEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.params import (
    SpeedChangeParams,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


class SpeedChangeEvent(MultiWalkerBaseEvent):
    """
    速度变化事件

    在指定步数时改变目标速度（仅适用于 move scenario）。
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
        step 后检查是否需要改变速度

        :param env: MultiWalker 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(SpeedChangeParams, self.params)
        current_step = ctx.get("step", 0)
        if current_step == p.trigger_step:
            # 检查是否是 move scenario
            from harl.envs.pettingzoo_mw.walker.multiwalker.mw_move import (
                MultiWalkerEnv as _env_move,
            )

            # env 类型为 MMARLMultiWalkerEnv，无需空值检查
            root_env = env.root_env
            if isinstance(root_env, _env_move):
                root_env.target_v = p.new_target_v
