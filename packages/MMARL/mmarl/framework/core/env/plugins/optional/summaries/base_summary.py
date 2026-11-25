"""
Summary 系统：用于 eval 完成后生成自定义报告

设计哲学：
- 单一职责：只负责报告生成，不负责数据收集
- 数据来源：从 Logger 的 test_data 和其他属性中获取
- 返回值：返回格式化的字符串（或 None 跳过）
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING, Type

if TYPE_CHECKING:
    from harl.common.base_logger import BaseLogger


@dataclass
class BaseSummaryParams:
    """Summary 参数基类"""
    pass


class BaseSummary(ABC):
    """
    Summary 基类：用于 eval 完成后生成自定义报告
    
    设计哲学：
    - 单一职责：只负责报告生成，不负责数据收集
    - 数据来源：从 Logger 的 test_data 和其他属性中获取
    - 返回值：返回格式化的字符串（或 None 跳过）
    """
    
    def __init__(self, name: str = "", params: BaseSummaryParams | None = None):
        self.name = name
        self.params = params
    
    @abstractmethod
    def generate(self, logger: "BaseLogger", ctx: dict[str, Any]) -> str | None:
        """
        生成报告内容
        
        :param logger: Logger 实例，可访问 test_data, eval_episode_rewards 等
        :param ctx: 上下文信息（如 eval_episode 数量等）
        :return: 格式化的报告字符串，或 None 跳过
        """
        pass


@dataclass
class SummarySpec:
    """Summary 配置规范"""
    name: str
    impl_cls: Type[BaseSummary]
    params: BaseSummaryParams | None = None
    
    def build(self) -> BaseSummary:
        """构造 Summary 实例，支持 override"""
        from mmarl.framework.core.env.plugins.core.overrides.override import resolve_class
        resolved_cls = resolve_class(self.impl_cls)
        return resolved_cls(name=self.name, params=self.params)
