"""
地图切换事件

在指定步数切换 Overcooked 地图布局。
"""

from typing import Any, cast

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from .base_event import OvercookedBaseEvent
from .params import LayoutChangeParams


class LayoutChangeEvent(OvercookedBaseEvent):
    """
    地图切换事件
    
    在指定 step 切换地图布局，测试智能体在不同地图的泛化能力。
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
        step 执行后调用：检查是否需要切换地图
        
        :param env: Overcooked 环境实例
        :param transition: transition 信息
        :param ctx: 上下文信息（包含 step）
        """
        if self.params is None:
            return
        params = cast(LayoutChangeParams, self.params)
        if ctx["step"] == params.trigger_step:
            # 重新生成 MDP
            new_layout = params.new_layout
            mdp = OvercookedGridworld.from_layout_name(new_layout)
            env.root_env.mdp = mdp
            # 重置 MLAM 和 MP（因为 MDP 改变了）
            env.root_env._mlam = None
            env.root_env._mp = None
            print(
                f"[Step {ctx['step']}] 地图切换为 {new_layout}"
            )

