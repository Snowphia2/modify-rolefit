"""
Event 抽象：定义环境事件的协议

设计原则：
- BaseEvent: 定义 event hook 的接口（on_reset, before_step, after_step）
- EventSpec: 描述一个 event 的配置（name, impl_cls, params）
- Event 通过 env wrapper 机制注入，实现脚本化场景
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Type, TYPE_CHECKING

if TYPE_CHECKING:
    from mmarl.framework.core.env.interface_base import (
        MMARLEnvInterfaceBase,
    )

# 导入 BaseParams 基类
from mmarl.framework.core.env.plugins.core.metrics.base_metric import BaseParams
from mmarl.framework.core.env.plugins.core.overrides.override import resolve_class


# ==============================================
# 【参数配置基类】
# =============================================


@dataclass
class BaseEventParams(BaseParams):
    """
    Event 参数配置基类

    所有 Event 的参数配置都应继承此类。
    子类可以定义具体的参数字段。
    """

    pass


# ==============================================
# 【Event 抽象】
# =============================================


class BaseEvent(ABC):
    """
    Event 基类：定义环境事件的协议

    Event 通过 env wrapper 机制注入，在 reset/step 周围被调用。
    用于实现脚本化场景（如"第 N 步改变摩擦""换 payload"等）。
    """

    def __init__(self, params: BaseEventParams | None = None) -> None:
        """
        初始化 Event

        :param params: Event 参数配置（dataclass 实例）
        """
        self.params = params

    @abstractmethod
    def on_reset(self, env: "MMARLEnvInterfaceBase", ctx: dict[str, Any]) -> None:
        """
        环境 reset 时调用

        :param env: 环境实例
        :param ctx: 上下文信息
        """
        pass

    @abstractmethod
    def before_step(
        self,
        env: "MMARLEnvInterfaceBase",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 执行前调用

        :param env: 环境实例
        :param actions: 动作列表
        :param ctx: 上下文信息
        """
        pass

    @abstractmethod
    def after_step(
        self,
        env: "MMARLEnvInterfaceBase",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 执行后调用

        :param env: 环境实例
        :param transition: transition 信息（obs, reward, done, info 等）
        :param ctx: 上下文信息
        """
        pass


@dataclass
class EventSpec:
    """
    Event 配置规范

    描述一个 event 的配置信息：
    - name: 逻辑名称（用于日志/显示）
    - impl_id: 注册表中的 ID（字符串，支持 Hydra 序列化）
    - params: 构造参数（dataclass 实例）
    """

    name: str
    impl_id: str
    params: BaseEventParams | None = None

    def build(self) -> BaseEvent:
        """
        构造 event 实例

        从注册表查找类，如果存在 override，会自动使用替换类。
        让 dataclass 自然报错，不做显式类型验证。

        :return: Event 实例
        """
        # 检查 ID 是否注册
        if self.impl_id not in EVENT_REGISTRY:
            raise ValueError(
                f"Event '{self.impl_id}' not found. "
                f"Available: {list(EVENT_REGISTRY.keys())}"
            )
        
        # 获取类并解析 override
        cls = EVENT_REGISTRY[self.impl_id]
        resolved_cls = resolve_class(cls)
        
        # 让 dataclass 自然报错，不做显式验证
        if self.params is None:
            return resolved_cls()
        
        # 支持 dict 解包（兼容旧代码）
        if isinstance(self.params, dict):
            return resolved_cls(params=self.params)
        
        # 支持 dataclass（新方式）：直接传递 params 对象
        return resolved_cls(params=self.params)


# ==============================================
# 【Event Registry】
# ==============================================

EVENT_REGISTRY: dict[str, Type[BaseEvent]] = {}
