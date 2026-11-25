"""
Playbook 抽象：定义环境脚本的规范

设计原则：
- BasePlaybook: 定义 playbook 的基类，支持配置覆写和自定义流程
- PlaybookSpec: 描述一个 playbook 的配置（与 MetricSpec/EventSpec 对齐）
- Playbook 通过 env wrapper 机制注入，实现脚本化场景
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Type, TYPE_CHECKING

if TYPE_CHECKING:
    from mmarl.framework.core.env.plugins.core.events import EventSpec
    from mmarl.framework.core.configs.configs import BaseEnvConfig
    from mmarl.framework.core.env.interface_base import (
        MMARLEnvInterfaceBase,
    )

# 导入 BaseParams 基类
from mmarl.framework.core.env.plugins.core.metrics.base_metric import BaseParams
from mmarl.framework.core.env.plugins.core.overrides.override import resolve_class


# ==============================================
# 【参数配置基类】
# ==============================================


@dataclass
class BasePlaybookParams(BaseParams):
    """
    Playbook 参数配置基类

    所有 Playbook 的参数配置都应继承此类。
    子类可以定义具体的参数字段。
    """

    pass


# ==============================================
# 【Playbook 抽象】
# ==============================================


class BasePlaybook(ABC):
    """
    Playbook 基类：支持配置覆写和自定义流程

    Playbook 可以：
    1. 包含一组 event（通过 get_events() 方法返回）
    2. 覆写环境配置（通过 apply_config_override 方法）
    3. 定义自定义流程逻辑（通过 on_reset、before_step、after_step 等方法）
    """

    def __init__(self, name: str, params: BasePlaybookParams | None = None) -> None:
        """
        初始化 playbook

        :param name: playbook 名称
        :param params: Playbook 参数配置（dataclass 实例）
        """
        self.name = name
        self.params = params

    @abstractmethod
    def get_events(self) -> list["EventSpec"]:
        """
        获取该 playbook 包含的 events 列表

        子类必须实现此方法，根据 params 返回对应的 EventSpec 列表。
        这是声明式配置的核心：Playbook 类负责定义自己的 events。

        :return: EventSpec 列表
        """
        pass

    def apply_config_override(self, env_cfg: "BaseEnvConfig") -> "BaseEnvConfig":
        """
        应用配置覆写

        子类可以覆写此方法来修改 env_cfg 的某些参数。
        例如：上坡 playbook 可以修改 terrain_config。

        :param env_cfg: 原始环境配置
        :return: 覆写后的环境配置（可以是原对象或新对象）
        """
        return env_cfg

    def on_reset(self, env: "MMARLEnvInterfaceBase", ctx: dict[str, Any]) -> None:
        """
        reset 时调用

        子类可以覆写此方法来实现自定义的 reset 逻辑。
        此方法会在所有 event 的 on_reset 之后调用。

        :param env: 环境实例
        :param ctx: 上下文信息
        """
        pass

    def before_step(
        self,
        env: "MMARLEnvInterfaceBase",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 执行前调用

        子类可以覆写此方法来实现自定义的 before_step 逻辑。
        此方法会在所有 event 的 before_step 之后调用。

        :param env: 环境实例
        :param actions: 动作列表
        :param ctx: 上下文信息
        """
        pass

    def after_step(
        self,
        env: "MMARLEnvInterfaceBase",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 执行后调用

        子类可以覆写此方法来实现自定义的 after_step 逻辑。
        此方法会在所有 event 的 after_step 之后调用。

        :param env: 环境实例
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        pass


@dataclass
class PlaybookSpec:
    """
    Playbook 配置规范（与 MetricSpec/EventSpec 对齐）

    描述一个 playbook 的配置信息：
    - name: 逻辑名称（用于日志/显示）
    - impl_id: 注册表中的 ID（字符串，支持 Hydra 序列化）
    - params: 构造参数（dataclass 实例）

    设计原则：
    - 声明式配置：ID + 参数 dataclass，支持 Hydra 完整序列化
    - 与 MetricSpec/EventSpec 保持一致的设计模式
    """

    name: str
    impl_id: str
    params: BasePlaybookParams | None = None

    def build(self) -> BasePlaybook:
        """
        构造 playbook 实例

        从注册表查找类，如果存在 override，会自动使用替换类。
        让 dataclass 自然报错，不做显式类型验证。

        :return: Playbook 实例
        """
        # 检查 ID 是否注册
        if self.impl_id not in PLAYBOOK_REGISTRY:
            raise ValueError(
                f"Playbook '{self.impl_id}' not found. "
                f"Available: {list(PLAYBOOK_REGISTRY.keys())}"
            )
        
        # 获取类并解析 override
        cls = PLAYBOOK_REGISTRY[self.impl_id]
        resolved_cls = resolve_class(cls)
        
        # 让 dataclass 自然报错，不做显式验证
        return resolved_cls(name=self.name, params=self.params)


# ==============================================
# 【Playbook Registry】
# ==============================================

PLAYBOOK_REGISTRY: dict[str, Type[BasePlaybook]] = {}
