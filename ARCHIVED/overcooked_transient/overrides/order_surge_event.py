"""
订单激增事件

动态修改环境中的订单配置，增加 bonus_orders 和 order_bonus。
"""

import random
from typing import Any, cast, TYPE_CHECKING
from dataclasses import dataclass

from overcooked_ai_py.mdp.overcooked_mdp import Recipe

from mmarl.framework.envs.overcooked.mmarl.events.base_event import (
    OvercookedBaseEvent,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.overcooked.mmarl.mmarl_overcooked_env import (
        MMARLOvercookedEnv,
    )


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class OrderSurgeParams:
    """订单激增参数"""

    bonus_order_count: int = 2  # 额外奖励订单数量
    order_bonus_multiplier: float = 2.0  # 奖励倍数（相对于原始 order_bonus）
    available_recipes: list[dict[str, Any]] | None = (
        None  # 可选订单列表（None 表示使用所有可用订单）
    )


# ════════════════════════════════════════════════════════════════
# Event 实现
# ════════════════════════════════════════════════════════════════


class OrderSurgeEvent(OvercookedBaseEvent):
    """
    订单激增事件

    在触发时：
    1. 增加 bonus_orders 数量
    2. 提高 order_bonus 倍数
    3. 同步更新 all_orders（确保约束：bonus_orders ⊆ all_orders）

    在恢复时：
    1. 恢复原始 bonus_orders
    2. 恢复原始 order_bonus
    3. 恢复原始 all_orders
    """

    # 存储原始配置（用于恢复）
    _original_bonus_orders: list[dict[str, Any]] | None = None
    _original_all_orders: list[dict[str, Any]] | None = None
    _original_order_bonus: int | None = None
    _is_active: bool = False

    def on_reset(
        self,
        env: "MMARLOvercookedEnv",
        ctx: dict[str, Any],  # type: ignore[name-defined]
    ) -> None:
        """环境 reset 时调用（无需操作）"""
        pass

    def before_step(
        self,
        env: "MMARLOvercookedEnv",  # type: ignore[name-defined]
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 执行前调用（无需操作）"""
        pass

    def after_step(
        self,
        env: "MMARLOvercookedEnv",  # type: ignore[name-defined]
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 执行后调用（无需操作）"""
        pass

    def on_trigger(
        self,
        env: "MMARLOvercookedEnv",
        ctx: dict[str, Any],  # type: ignore[name-defined]
    ) -> None:
        """
        触发订单激增

        :param env: Overcooked 环境实例
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        params = cast(OrderSurgeParams, self.params)

        # 保存原始配置（仅在第一次触发时保存，或恢复后再次触发时重新保存）
        if not self._is_active or self._original_bonus_orders is None:
            mdp = env.root_env.mdp
            # 兼容处理：orders 可能是字典列表或 Recipe 对象列表
            self._original_bonus_orders = [
                order if isinstance(order, dict) else order.to_dict()
                for order in mdp.start_bonus_orders
            ]
            self._original_all_orders = [
                order if isinstance(order, dict) else order.to_dict()
                for order in mdp.start_all_orders
            ]
            self._original_order_bonus = mdp.order_bonus

        # 确定可用的订单列表
        if params.available_recipes is None:
            # 使用所有可用订单
            available_recipes = list(Recipe.ALL_RECIPES)
        else:
            # 使用指定的订单
            available_recipes = [
                Recipe.from_dict(recipe_dict)
                for recipe_dict in params.available_recipes
            ]

        # 随机选择 bonus_order_count 个订单
        selected_recipes = random.sample(
            available_recipes,
            min(params.bonus_order_count, len(available_recipes)),
        )

        # 应用订单激增
        # 注意：start_bonus_orders 约定存储字典列表，需要转换
        mdp = env.root_env.mdp
        new_bonus_orders = [recipe.to_dict() for recipe in selected_recipes]
        mdp.start_bonus_orders = new_bonus_orders
        mdp.order_bonus = int(
            self._original_order_bonus * params.order_bonus_multiplier
        )

        # 确保 bonus_orders ⊆ all_orders（Overcooked 约束）
        # 将新的 bonus orders 合并到 all_orders 中
        # 注意：不能用 frozenset，因为它会丢失重复元素（如 ["onion", "onion", "onion"]）
        def order_key(o: dict) -> tuple:
            return tuple(sorted(o.get("ingredients", [])))

        existing_keys = {order_key(o) for o in mdp.start_all_orders}
        for bonus_order in new_bonus_orders:
            if order_key(bonus_order) not in existing_keys:
                mdp.start_all_orders.append(bonus_order)
                existing_keys.add(order_key(bonus_order))

        self._is_active = True

        print(
            f"[OrderSurge] 触发订单激增: {params.bonus_order_count} 个 bonus orders, "
            f"order_bonus={mdp.order_bonus}"
        )

    def on_recover(
        self,
        env: "MMARLOvercookedEnv",
        ctx: dict[str, Any],  # type: ignore[name-defined]
    ) -> None:
        """
        恢复原始订单配置

        :param env: Overcooked 环境实例
        :param ctx: 上下文信息
        """
        if not self._is_active:
            return

        # 如果原始配置未保存，说明从未触发过，无需恢复
        if (
            self._original_bonus_orders is None
            or self._original_all_orders is None
            or self._original_order_bonus is None
        ):
            self._is_active = False
            return

        # 恢复原始配置
        # 注意：start_bonus_orders 和 start_all_orders 约定存储字典列表
        mdp = env.root_env.mdp
        mdp.start_bonus_orders = self._original_bonus_orders
        mdp.start_all_orders = self._original_all_orders
        mdp.order_bonus = self._original_order_bonus

        self._is_active = False
        # 注意：不清除 _original_bonus_orders 和 _original_order_bonus，
        # 以便下次触发时可以直接使用原始配置

        print("[OrderSurge] 恢复原始订单配置")
