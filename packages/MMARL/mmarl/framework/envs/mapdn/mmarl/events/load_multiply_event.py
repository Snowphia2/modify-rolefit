"""
负载乘法事件

在指定步数时乘以负载（无功功率）。
"""

from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.mapdn.mmarl.events.base_event import MapdnBaseEvent
from mmarl.framework.envs.mapdn.mmarl.events.params import LoadMultiplyParams

if TYPE_CHECKING:
    from mmarl.framework.envs.mapdn.mmarl.mmarl_mapdn_env import MMARLMapdnEnv


class LoadMultiplyEvent(MapdnBaseEvent):
    """
    负载乘法事件

    在指定步数时乘以负载（无功功率）。
    """

    def on_reset(self, env: "MMARLMapdnEnv", ctx: dict[str, Any]) -> None:
        """重置时不做任何操作"""
        pass

    def before_step(
        self,
        env: "MMARLMapdnEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 前不做任何操作"""
        pass

    def after_step(
        self,
        env: "MMARLMapdnEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 后检查是否需要乘以负载

        :param env: MAPDN 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(LoadMultiplyParams, self.params)
        current_step = ctx.get("step", 0)
        if current_step == p.trigger_step:
            root_env = env.root_env
            if hasattr(root_env, "powergrid") and root_env.powergrid is not None:
                if hasattr(root_env.powergrid, "load"):
                    root_env.powergrid.load["q_mvar"] *= p.multiplier
