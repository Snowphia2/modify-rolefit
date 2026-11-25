"""
Overcooked 环境配置类

定义 Overcooked 环境的所有配置参数。
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class OvercookedEnvConfig:
    """
    Overcooked 环境配置类
    
    包含 Overcooked 环境的所有参数。
    """
    
    # ════════════════════════════════════════════════════════════════
    # 基础参数
    # ════════════════════════════════════════════════════════════════
    layout_name: str = "cramped_room"  # 地图名称
    horizon: int = 400                # episode 最大步数
    num_mdp: int = 1                  # MDP 数量（支持多地图切换）
    
    # ════════════════════════════════════════════════════════════════
    # 奖励塑形参数
    # ════════════════════════════════════════════════════════════════
    rew_shaping_params: Optional[dict[str, Any]] = None  # 奖励塑形参数
    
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




