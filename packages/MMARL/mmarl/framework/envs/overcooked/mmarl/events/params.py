"""
Overcooked Event 参数配置类

定义所有 Overcooked Event 的参数配置 dataclass。
"""

from dataclasses import dataclass

from mmarl.framework.core.env.plugins.core.events import BaseEventParams


@dataclass
class LayoutChangeParams(BaseEventParams):
    """
    地图切换事件参数
    
    :param trigger_step: 触发切换的步数
    :param new_layout: 新地图名称（如 "cramped_room", "asymmetric_advantages" 等）
    """
    trigger_step: int
    new_layout: str


@dataclass
class IngredientSpeedParams(BaseEventParams):
    """
    食材补充速度事件参数
    
    :param trigger_step: 触发改变的步数
    :param respawn_time_multiplier: 补充时间倍数（1.5 = 补充速度加快 50%）
    """
    trigger_step: int
    respawn_time_multiplier: float


@dataclass
class RecipeChangeParams(BaseEventParams):
    """
    配方需求变化事件参数
    
    :param trigger_step: 触发改变的步数
    :param required_ingredients: 所需食材列表（如 ["onion", "onion", "tomato"]）
    """
    trigger_step: int
    required_ingredients: list[str]




