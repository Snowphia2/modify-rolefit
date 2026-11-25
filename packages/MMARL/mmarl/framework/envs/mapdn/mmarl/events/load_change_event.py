"""
负载变化事件（已废弃）

在指定步数时改变负载（无功功率）。

已废弃：请使用 LoadAddEvent 或 LoadMultiplyEvent 替代。
"""

import warnings
from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.mapdn.mmarl.events.base_event import MapdnBaseEvent
from mmarl.framework.envs.mapdn.mmarl.events.params import LoadChangeParams

if TYPE_CHECKING:
    from mmarl.framework.envs.mapdn.mmarl.mmarl_mapdn_env import MMARLMapdnEnv


class LoadChangeEvent(MapdnBaseEvent):
    """
    负载变化事件（已废弃）

    在指定步数时改变负载（无功功率）。

    已废弃：请使用 LoadAddEvent 或 LoadMultiplyEvent 替代。
    """

    def __init__(self, params: LoadChangeParams | None = None) -> None:
        warnings.warn(
            "LoadChangeEvent 已废弃，请使用 LoadAddEvent 或 LoadMultiplyEvent 替代",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(params)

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
        step 后检查是否需要改变负载

        :param env: MAPDN 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(LoadChangeParams, self.params)
        current_step = ctx.get("step", 0)
        if current_step == p.trigger_step:
            # 修改负载（无功功率）
            # env 类型为 MMARLMapdnEnv，无需空值检查
            root_env = env.root_env
            if hasattr(root_env, "powergrid") and root_env.powergrid is not None:
                if hasattr(root_env.powergrid, "load"):
                    root_env.powergrid.load["q_mvar"] = (
                        root_env.powergrid.load["q_mvar"] * p.multiplier
                    )
