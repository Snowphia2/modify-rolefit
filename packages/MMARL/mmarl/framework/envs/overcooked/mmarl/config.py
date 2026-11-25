"""
Overcooked 环境配置类

定义 OvercookedEnvConfig，继承自 BaseEnvConfig，包含 Overcooked 环境的所有参数。
"""

from dataclasses import dataclass, field
from typing import Any

from mmarl.framework.core.configs.configs import BaseEnvConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec


@dataclass
class OvercookedEnvConfig(BaseEnvConfig):
    """
    Overcooked 环境配置
    
    包含 Overcooked 环境的所有参数，以及 metric_cfgs 和 playbook_specs。
    """
    
    env_id: EnvId = EnvId.OVERCOOKED  # type: ignore[assignment]
    
    # ════════════════════════════════════════════════════════════════
    # 环境基础参数
    # ════════════════════════════════════════════════════════════════
    layout_name: str = "cramped_room"  # 地图名称
    horizon: int = 400                 # episode 最大步数
    max_cycles: int = 400               # 最大周期数（与 horizon 保持一致）
    num_mdp: int = 1                   # MDP 数量（支持多地图切换）
    
    # ════════════════════════════════════════════════════════════════
    # 奖励塑形参数
    # ════════════════════════════════════════════════════════════════
    placement_in_pot_rew: float = 3.0
    dish_pickup_reward: float = 3.0
    soup_pickup_reward: float = 5.0
    
    # ════════════════════════════════════════════════════════════════
    # 奖励塑形控制
    # ════════════════════════════════════════════════════════════════
    reward_shaping_factor: float = 1.0      # shaped reward 系数（0.0-1.0）
    reward_shaping_horizon: int = 0         # 退火步数（0 表示不退火）
    
    # ════════════════════════════════════════════════════════════════
    # MDP 参数（可选覆盖）
    # ════════════════════════════════════════════════════════════════
    start_bonus_orders: list[dict[str, Any]] = field(default_factory=list)
    start_all_orders: list[dict[str, Any]] = field(default_factory=list)
    num_items_for_soup: int = 3
    order_bonus: int = 2
    old_dynamics: bool = False
    
    # ════════════════════════════════════════════════════════════════
    # MMARL 扩展
    # ════════════════════════════════════════════════════════════════
    metric_cfgs: list[MetricSpec] = field(default_factory=list)
    playbook_specs: list[PlaybookSpec] = field(default_factory=list)
    
    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构
        
        :return: HARL env_args 字典
        """
        # 构建奖励塑形参数字典
        rew_shaping_params = {
            "PLACEMENT_IN_POT_REW": self.placement_in_pot_rew,
            "DISH_PICKUP_REWARD": self.dish_pickup_reward,
            "SOUP_PICKUP_REWARD": self.soup_pickup_reward,
            "DISH_DISP_DISTANCE_REW": 0,
            "POT_DISTANCE_REW": 0,
            "SOUP_DISTANCE_REW": 0,
        }
        
        env_args = {
            "layout_name": self.layout_name,
            "horizon": self.horizon,
            "num_mdp": self.num_mdp,
            "rew_shaping_params": rew_shaping_params,
            "reward_shaping_factor": self.reward_shaping_factor,
            "reward_shaping_horizon": self.reward_shaping_horizon,
        }
        
        # 添加可选的 MDP 参数
        if self.start_bonus_orders:
            env_args["start_bonus_orders"] = self.start_bonus_orders
        if self.start_all_orders:
            env_args["start_all_orders"] = self.start_all_orders
        if self.num_items_for_soup != 3:
            env_args["num_items_for_soup"] = self.num_items_for_soup
        if self.order_bonus != 2:
            env_args["order_bonus"] = self.order_bonus
        if self.old_dynamics:
            env_args["old_dynamics"] = self.old_dynamics
        
        return env_args
    
    def get_default_metric_specs(self) -> list[MetricSpec]:
        """
        获取默认的 Metric 配置列表
        
        子类可以覆写此方法以提供默认的 metrics。
        
        :return: MetricSpec 列表
        """
        # 暂时返回空列表，后续可以添加默认 metrics
        return []




