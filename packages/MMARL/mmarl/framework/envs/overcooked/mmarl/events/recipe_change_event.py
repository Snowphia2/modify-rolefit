"""
配方需求变化事件

在指定步数改变所需配方。
"""

from typing import Any, cast

from overcooked_ai_py.mdp.overcooked_mdp import Recipe

from .base_event import OvercookedBaseEvent
from .params import RecipeChangeParams


class RecipeChangeEvent(OvercookedBaseEvent):
    """
    配方需求变化事件
    
    改变所需配方，测试智能体在不同订单需求下的表现。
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
        """step 执行前调用（无需操作）"""
        pass
    
    def after_step(
        self,
        env: "MMARLOvercookedEnv",  # type: ignore[name-defined]
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 执行后调用：检查是否需要改变配方需求
        
        :param env: Overcooked 环境实例
        :param transition: transition 信息
        :param ctx: 上下文信息（包含 step）
        """
        if self.params is None:
            return
        params = cast(RecipeChangeParams, self.params)
        if ctx["step"] == params.trigger_step:
            # 创建新配方
            required_ingredients = params.required_ingredients
            new_recipe = Recipe(required_ingredients)
            
            # 修改 MDP 的订单列表
            # 注意：这里修改的是当前状态的订单，而不是 MDP 的默认订单
            # 如果需要修改 MDP 的默认订单，需要在 reset 时修改
            state = env.root_env.state
            # 修改 bonus_orders 和 all_orders
            # 注意：OvercookedState 的订单是只读的，需要通过修改 MDP 来实现
            # 这里先打印信息，实际实现需要修改 MDP 的 start_bonus_orders
            print(
                f"[Step {ctx['step']}] 配方需求改变为: {required_ingredients}"
            )
            # TODO: 实现配方需求改变逻辑
            # 需要在 reset 时修改 MDP 的 start_bonus_orders 和 start_all_orders

