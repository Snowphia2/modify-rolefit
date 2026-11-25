"""
汤品交付统计 Metric

统计汤品交付数量。
"""

from .base_metric import OvercookedBaseMetric, OvercookedStepTransition


class SoupDeliveryMetric(OvercookedBaseMetric):
    """
    汤品交付统计 Metric
    
    统计每个 episode 中汤品交付的总数量。
    从 root_env.game_stats 获取交付事件。
    """
    
    def __init__(self, params=None):
        """
        初始化 SoupDeliveryMetric
        
        :param params: Metric 参数配置（可选）
        """
        super().__init__(params)
        self.total_deliveries = 0
    
    def on_reset(self, env) -> None:
        """
        环境 reset 时调用，重置计数器
        
        :param env: Overcooked 环境实例
        """
        self.total_deliveries = 0
    
    def after_step(self, transition: OvercookedStepTransition) -> float | None:
        """
        每个 step 结束时调用，统计交付数量
        
        :param transition: Step 转换数据结构
        :return: 当前累计交付数量
        """
        # 从 root_env.game_stats 获取交付事件
        # game_stats["soup_delivery"] 是一个列表，每个元素对应一个智能体的事件列表
        events = transition.env.root_env.game_stats.get("soup_delivery", [])
        
        # 统计本 step 的交付数量
        step_deliveries = sum(len(e) for e in events)
        
        if step_deliveries > 0:
            self.total_deliveries += step_deliveries
        
        return float(self.total_deliveries)




