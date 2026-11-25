"""
Overcooked Event 系统

提供 Overcooked 环境的 Event 基类和核心 Events。
"""

from mmarl.framework.core.env.plugins.core.events import EVENT_REGISTRY

from .base_event import OvercookedBaseEvent
from .params import (
    BaseEventParams,
    LayoutChangeParams,
    IngredientSpeedParams,
    RecipeChangeParams,
)
from .layout_change_event import LayoutChangeEvent
from .ingredient_speed_event import IngredientSpeedEvent
from .recipe_change_event import RecipeChangeEvent

# ==============================================
# 【注册 Overcooked Events】
# ==============================================

EVENT_REGISTRY["overcooked.layout_change"] = LayoutChangeEvent
EVENT_REGISTRY["overcooked.ingredient_speed"] = IngredientSpeedEvent
EVENT_REGISTRY["overcooked.recipe_change"] = RecipeChangeEvent

__all__ = [
    "OvercookedBaseEvent",
    "BaseEventParams",
    "LayoutChangeParams",
    "IngredientSpeedParams",
    "RecipeChangeParams",
    "LayoutChangeEvent",
    "IngredientSpeedEvent",
    "RecipeChangeEvent",
]

