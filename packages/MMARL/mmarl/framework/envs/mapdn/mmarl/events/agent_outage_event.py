"""
Agent Outage 事件

在指定步数时使某个 agent 发生 outage（降低动作输出）。
"""

from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.mapdn.mmarl.events.base_event import MapdnBaseEvent
from mmarl.framework.envs.mapdn.mmarl.events.params import AgentOutageParams

if TYPE_CHECKING:
    from mmarl.framework.envs.mapdn.mmarl.mmarl_mapdn_env import MMARLMapdnEnv


class AgentOutageEvent(MapdnBaseEvent):
    """
    Agent Outage 事件

    在指定步数时使某个 agent 发生 outage（降低动作输出）。
    与完全禁用不同，这里通过缩放动作来模拟降额运行。
    """

    def __init__(self, params: AgentOutageParams | None = None) -> None:
        """
        初始化 agent outage 事件

        :param params: Event 参数配置
        """
        super().__init__(params)
        self._is_outaged = False

    def on_reset(
        self, env: "MMARLMapdnEnv", ctx: dict[str, Any]
    ) -> None:
        """重置时恢复 agent"""
        self._is_outaged = False

    def before_step(
        self,
        env: "MMARLMapdnEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 前检查是否需要触发 outage，如果已 outage 则降低动作输出

        :param env: MAPDN 环境实例（类型已特化）
        :param actions: 动作列表
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(AgentOutageParams, self.params)
        current_step = ctx.get("step", 0)

        # 触发 outage
        if current_step == p.trigger_step and not self._is_outaged:
            self._is_outaged = True

        # 如果已 outage，降低动作输出（模拟降额运行）
        if self._is_outaged:
            idx = p.agent_idx
            if 0 <= idx < len(actions):
                # 缩放动作而非清零
                actions[idx] = actions[idx] * (1 - p.action_reduction)

    def after_step(
        self,
        env: "MMARLMapdnEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 后不做任何操作"""
        pass
