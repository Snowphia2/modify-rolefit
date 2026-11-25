"""
事件计数器 Metric

统计特定事件发生次数。
"""

from dataclasses import dataclass
from typing import cast

from mmarl.framework.core.env.plugins.core.metrics.base_metric import BaseMetricParams

from .base_metric import OvercookedBaseMetric, OvercookedStepTransition


@dataclass
class EventCountParams(BaseMetricParams):
    """
    事件计数器参数配置
    
    :param event_name: 要统计的事件名称（如 "soup_pickup", "dish_pickup" 等）
    """
    event_name: str


class EventCountMetric(OvercookedBaseMetric):
    """
    事件计数器 Metric
    
    统计特定事件发生次数。
    从 root_env.game_stats 获取事件信息。
    """
    
    def __init__(self, params: EventCountParams | None = None):
        """
        初始化 EventCountMetric
        
        :param params: Metric 参数配置（必须包含 event_name）
        """
        super().__init__(params)
        if params is None:
            raise ValueError("EventCountParams must be provided")
        if not params.event_name:
            raise ValueError("event_name must be specified in EventCountParams")
    
    def on_reset(self, env) -> None:
        """环境 reset 时调用（无需操作）"""
        pass
    
    def after_step(self, transition: OvercookedStepTransition) -> float | None:
        """
        每个 step 结束时调用，统计事件数量
        
        :param transition: Step 转换数据结构
        :return: 当前累计事件数量
        """
        if self.params is None:
            return None
        params = cast(EventCountParams, self.params)
        # 从 root_env.game_stats 获取事件
        events = transition.env.root_env.game_stats.get(
            params.event_name, []
        )
        
        # 统计事件数量（events 是列表，每个元素对应一个智能体的事件列表）
        total_count = sum(len(e) for e in events)
        
        return float(total_count)

