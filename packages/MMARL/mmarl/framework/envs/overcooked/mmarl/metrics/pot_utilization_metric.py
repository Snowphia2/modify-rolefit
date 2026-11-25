"""
锅利用率 Metric

测量锅的利用率：正在使用的锅数量 / 总锅数量。
"""

from .base_metric import OvercookedBaseMetric, OvercookedStepTransition


class PotUtilizationMetric(OvercookedBaseMetric):
    """
    锅利用率 Metric
    
    测量锅的利用率：正在使用的锅数量 / 总锅数量。
    用于评估资源利用效率。
    """
    
    def __init__(self, params=None):
        """
        初始化 PotUtilizationMetric
        
        :param params: Metric 参数配置（可选）
        """
        super().__init__(params)
    
    def on_reset(self, env) -> None:
        """环境 reset 时调用（无需操作）"""
        pass
    
    def after_step(self, transition: OvercookedStepTransition) -> float | None:
        """
        每个 step 结束时调用，计算锅利用率
        
        :param transition: Step 转换数据结构
        :return: 锅利用率（0.0-1.0）
        """
        state = transition.env.root_env.state
        mdp = transition.env.root_env.mdp
        
        # 获取所有锅的位置
        pot_positions = mdp.get_pot_locations()
        total_pots = len(pot_positions)
        
        if total_pots == 0:
            # 没有锅，返回 None
            return None
        
        # 统计正在使用的锅（有 soup 对象且非 idle 状态）
        active_pots = 0
        for pot_pos in pot_positions:
            if state.has_object(pot_pos):
                soup = state.get_object(pot_pos)
                if soup.name == "soup" and not soup.is_idle:
                    active_pots += 1
        
        return float(active_pots / total_pots)

