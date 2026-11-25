"""
食材补充速度事件

在指定步数改变食材补充速度。
"""

from typing import Any, cast

from .base_event import OvercookedBaseEvent
from .params import IngredientSpeedParams


class IngredientSpeedEvent(OvercookedBaseEvent):
    """
    食材补充速度事件
    
    改变食材补充速度，测试智能体在动态环境中的适应能力。
    注意：Overcooked 的食材补充速度由 MDP 的 respawn 参数控制，
    但当前 OvercookedGridworld 不直接暴露此参数，此 Event 作为占位符。
    """
    
    def on_reset(
        self, env: "MMARLOvercookedEnv", ctx: dict[str, Any]  # type: ignore[name-defined]
    ) -> None:
        """环境 reset 时调用（无需操作）"""
        pass
    
    def before_step(
        self,
        env: "MMARLOvercookedEnv",  # type: ignore[name-defined]
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 执行前调用：检查是否需要改变补充速度
        
        :param env: Overcooked 环境实例
        :param actions: 动作列表
        :param ctx: 上下文信息（包含 step）
        """
        if self.params is None:
            return
        params = cast(IngredientSpeedParams, self.params)
        if ctx["step"] == params.trigger_step:
            # TODO: 实现食材补充速度改变逻辑
            # 当前 OvercookedGridworld 不直接暴露 respawn 参数，
            # 需要修改 MDP 或通过其他方式实现
            print(
                f"[Step {ctx['step']}] 食材补充速度倍数: {params.respawn_time_multiplier}"
            )
    
    def after_step(
        self,
        env: "MMARLOvercookedEnv",  # type: ignore[name-defined]
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 执行后调用（无需操作）"""
        pass

