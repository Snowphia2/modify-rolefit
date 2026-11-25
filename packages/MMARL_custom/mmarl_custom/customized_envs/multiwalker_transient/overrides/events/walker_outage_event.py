"""
Walker Outage 事件

在指定步数时使某个 walker 发生 outage（降低 motor 出力）。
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
class WalkerOutageParams(BaseEventParams):
    """Walker Outage 事件参数"""
    
    trigger_step: int
    walker_idx: int
    motor_reduction_factor: float  # 0.0-1.0，0 表示完全 outage，1 表示无影响


class WalkerOutageEvent(MultiWalkerBaseEvent):
    """
    Walker Outage 事件
    
    在指定步数时使某个 walker 发生 outage（降低 motor 出力）。
    与 WalkerParalyzeEvent 不同，这里不完全清零动作，而是降额运行。
    """

    def __init__(self, params: WalkerOutageParams | None = None) -> None:
        """
        初始化 walker outage 事件
        
        :param params: Event 参数配置
        """
        super().__init__(params)
        self._is_outaged = False

    def on_reset(
        self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]
    ) -> None:
        """重置时恢复 walker"""
        self._is_outaged = False
        
        # 类型检查：确保是自定义的 MultiWalkerEnv
        from ..mw_transient_env import MultiWalkerEnv
        
        if isinstance(env.root_env, MultiWalkerEnv):
            # type: ignore[attr-defined] - 自定义 MultiWalkerEnv 包含此属性
            env.root_env.outage_status.fill(False)  # type: ignore[attr-defined]

    def before_step(
        self,
        env: "MMARLMultiWalkerEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 前检查是否需要触发 outage，如果已 outage 则降低动作输出
        
        :param env: MultiWalker 环境实例（类型已特化）
        :param actions: 动作列表
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(WalkerOutageParams, self.params)
        current_step = ctx.get("step", 0)
        
        # 触发 outage
        if current_step == p.trigger_step and not self._is_outaged:
            self._is_outaged = True
            
            # 类型检查：确保是自定义的 MultiWalkerEnv
            from ..mw_transient_env import MultiWalkerEnv
            
            if isinstance(env.root_env, MultiWalkerEnv):
                # type: ignore[attr-defined] - 自定义 MultiWalkerEnv 包含此属性
                env.root_env.outage_status[p.walker_idx] = True  # type: ignore[attr-defined]

        # 如果已 outage，降低动作输出（模拟降额运行）
        if self._is_outaged:
            idx = p.walker_idx
            if 0 <= idx < len(actions):
                # 缩放动作而非清零
                actions[idx] = [
                    a * (1 - p.motor_reduction_factor) 
                    for a in actions[idx]
                ]

    def after_step(
        self,
        env: "MMARLMultiWalkerEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 后不做任何操作"""
        pass

