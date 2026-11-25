"""
协作效率指标 Metric

测量协作效率：同时在锅附近的次数占比。
"""

from .base_metric import OvercookedBaseMetric, OvercookedStepTransition


class CoordinationMetric(OvercookedBaseMetric):
    """
    协作效率指标 Metric
    
    测量协作效率：两个智能体同时在锅附近的次数占比。
    用于评估智能体的协作能力。
    """
    
    def __init__(self, params=None):
        """
        初始化 CoordinationMetric
        
        :param params: Metric 参数配置（可选）
        """
        super().__init__(params)
        self.coordination_steps = 0
        self.total_steps = 0
    
    def on_reset(self, env) -> None:
        """
        环境 reset 时调用，重置计数器
        
        :param env: Overcooked 环境实例
        """
        self.coordination_steps = 0
        self.total_steps = 0
    
    def after_step(self, transition: OvercookedStepTransition) -> float | None:
        """
        每个 step 结束时调用，计算协作效率
        
        :param transition: Step 转换数据结构
        :return: 协作效率（0.0-1.0）
        """
        self.total_steps += 1
        
        state = transition.env.root_env.state
        
        # 获取锅的位置（从 MDP 获取，而不是从 state.objects）
        # state.objects 只包含放置的对象（如 soup），不包含地形（如 pot）
        mdp = transition.env.root_env.mdp
        pot_positions = mdp.get_pot_locations()
        
        if not pot_positions:
            # 没有锅，返回 None
            return None
        
        # 获取智能体位置
        player_positions = state.player_positions
        
        # 检查两个智能体是否都在锅附近（曼哈顿距离 <= 2）
        both_near_pot = all(
            any(
                abs(pp[0] - pot[0]) + abs(pp[1] - pot[1]) <= 2
                for pot in pot_positions
            )
            for pp in player_positions
        )
        
        if both_near_pot:
            self.coordination_steps += 1
        
        # 返回协作效率
        if self.total_steps == 0:
            return None
        
        return float(self.coordination_steps / self.total_steps)

