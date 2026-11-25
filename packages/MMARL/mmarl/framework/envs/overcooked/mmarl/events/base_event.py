"""
Overcooked 专用 Event 基类

提供 Overcooked 环境的专用类型注解和基类，避免在每个 event 中重复定义。
"""

from abc import abstractmethod
from typing import Any, TYPE_CHECKING

from mmarl.framework.core.env.plugins.core.events import BaseEvent

if TYPE_CHECKING:
    from mmarl.framework.envs.overcooked.mmarl.mmarl_overcooked_env import (
        MMARLOvercookedEnv,
    )


class OvercookedBaseEvent(BaseEvent):
    """
    Overcooked 专用 Event 基类
    
    所有需要访问 Overcooked 环境特定属性的 Event 都应继承此类。
    提供正确的类型注解，避免在每个子类中重复定义和空值检查。
    """
    
    @abstractmethod
    def on_reset(
        self, env: "MMARLOvercookedEnv", ctx: dict[str, Any]
    ) -> None:  # type: ignore[override]
        """
        环境 reset 时调用
        
        子类必须实现此方法以实现具体的 reset 逻辑。
        此方法接收 MMARLOvercookedEnv，提供完整的类型支持。
        
        :param env: Overcooked 环境实例（类型已特化）
        :param ctx: 上下文信息
        """
        pass
    
    @abstractmethod
    def before_step(
        self,
        env: "MMARLOvercookedEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:  # type: ignore[override]
        """
        step 执行前调用
        
        子类必须实现此方法以实现具体的 before_step 逻辑。
        此方法接收 MMARLOvercookedEnv，提供完整的类型支持。
        
        :param env: Overcooked 环境实例（类型已特化）
        :param actions: 动作列表
        :param ctx: 上下文信息
        """
        pass
    
    @abstractmethod
    def after_step(
        self,
        env: "MMARLOvercookedEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:  # type: ignore[override]
        """
        step 执行后调用
        
        子类必须实现此方法以实现具体的 after_step 逻辑。
        此方法接收 MMARLOvercookedEnv，提供完整的类型支持。
        
        :param env: Overcooked 环境实例（类型已特化）
        :param transition: transition 信息（obs, reward, done, info 等）
        :param ctx: 上下文信息
        """
        pass




