"""
Overcooked 专用 Playbook 基类

提供 Overcooked 环境的专用类型注解和基类，避免在每个 playbook 中重复定义。
"""

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybook

if TYPE_CHECKING:
    from mmarl.framework.core.env.plugins.core.events import EventSpec
    from mmarl.framework.envs.overcooked.mmarl.config import OvercookedEnvConfig
    from mmarl.framework.envs.overcooked.mmarl.mmarl_overcooked_env import (
        MMARLOvercookedEnv,
    )


class OvercookedBasePlaybook(BasePlaybook):
    """
    Overcooked 专用 Playbook 基类
    
    所有需要访问 Overcooked 环境特定属性的 Playbook 都应继承此类。
    提供正确的类型注解，避免在每个子类中重复定义和空值检查。
    """
    
    @abstractmethod
    def get_events(self) -> list["EventSpec"]:
        """
        获取该 playbook 包含的 events 列表
        
        子类必须实现此方法，根据 params 返回对应的 EventSpec 列表。
        这是声明式配置的核心：Playbook 类负责定义自己的 events。
        
        :return: EventSpec 列表
        """
        pass
    
    def apply_config_override(
        self, env_cfg: "OvercookedEnvConfig"
    ) -> "OvercookedEnvConfig":  # type: ignore[override]
        """
        应用配置覆写
        
        子类可以覆写此方法来修改 env_cfg 的某些参数。
        例如：压力测试 playbook 可以缩短 horizon。
        
        此方法接收 OvercookedEnvConfig，提供完整的类型支持。
        
        :param env_cfg: 原始环境配置（Overcooked 专用类型）
        :return: 覆写后的环境配置（可以是原对象或新对象）
        """
        return env_cfg
    
    def on_reset(
        self, env: "MMARLOvercookedEnv", ctx: dict[str, Any]  # type: ignore[name-defined]
    ) -> None:  # type: ignore[override]
        """
        reset 时调用
        
        子类可以覆写此方法来实现自定义的 reset 逻辑。
        此方法会在所有 event 的 on_reset 之后调用。
        
        此方法接收 MMARLOvercookedEnv，提供完整的类型支持。
        
        :param env: Overcooked 环境实例（类型已特化）
        :param ctx: 上下文信息
        """
        pass
    
    def before_step(
        self,
        env: "MMARLOvercookedEnv",  # type: ignore[name-defined]
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:  # type: ignore[override]
        """
        step 执行前调用
        
        子类可以覆写此方法来实现自定义的 before_step 逻辑。
        此方法会在所有 event 的 before_step 之后调用。
        
        此方法接收 MMARLOvercookedEnv，提供完整的类型支持。
        
        :param env: Overcooked 环境实例（类型已特化）
        :param actions: 动作列表
        :param ctx: 上下文信息
        """
        pass
    
    def after_step(
        self,
        env: "MMARLOvercookedEnv",  # type: ignore[name-defined]
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:  # type: ignore[override]
        """
        step 执行后调用
        
        子类可以覆写此方法来实现自定义的 after_step 逻辑。
        此方法会在所有 event 的 after_step 之后调用。
        
        此方法接收 MMARLOvercookedEnv，提供完整的类型支持。
        
        :param env: Overcooked 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        pass




