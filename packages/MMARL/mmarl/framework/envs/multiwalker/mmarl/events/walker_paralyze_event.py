"""
Walker 瘫痪事件

在指定步数时使某个 walker 瘫痪（停止动作）。
"""

from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.multiwalker.mmarl.events.base_event import (
    MultiWalkerBaseEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.params import (
    WalkerParalyzeParams,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


class WalkerParalyzeEvent(MultiWalkerBaseEvent):
    """
    Walker 瘫痪事件

    在指定步数时使某个 walker 瘫痪（停止动作）。
    """

    def __init__(self, params: WalkerParalyzeParams | None = None) -> None:
        """
        初始化 walker 瘫痪事件

        :param params: Event 参数配置
        """
        super().__init__(params)
        self._paralyzed = False

    def on_reset(
        self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]
    ) -> None:
        """重置时恢复 walker"""
        self._paralyzed = False

    def before_step(
        self,
        env: "MMARLMultiWalkerEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 前检查是否需要瘫痪 walker，如果已瘫痪则清零动作

        :param env: MultiWalker 环境实例（类型已特化）
        :param actions: 动作列表
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(WalkerParalyzeParams, self.params)
        current_step = ctx.get("step", 0)
        if current_step >= p.trigger_step and not self._paralyzed:
            self._paralyzed = True

        # 如果已瘫痪，将对应 walker 的动作置零
        if self._paralyzed and 0 <= p.walker_idx < len(actions):
            actions[p.walker_idx] = [0.0] * len(actions[p.walker_idx])

    def after_step(
        self,
        env: "MMARLMultiWalkerEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 后不做任何操作"""
        pass
