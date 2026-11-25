"""
随机扰动 Playbook：训练时渐进式扰动策略

阶段 1（step 0-500）：无扰动阶段，让模型学习基本行走技能
阶段 2（step 500-1000）：随机扰动阶段，每个 step 都有概率触发扰动
"""

import random
from typing import Any, TYPE_CHECKING, cast
from dataclasses import dataclass, field

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


@dataclass
class RandomDisturbanceParams(BasePlaybookParams):
    """
    随机扰动 Playbook 参数

    :param warm_up_steps: 预热步数，之前不触发扰动（默认 500）
    :param friction_prob: 每 step 触发摩擦力变化的概率（默认 0.05 = 5%）
    :param mass_prob: 每 step 触发质量变化的概率（默认 0.05 = 5%）
    :param friction_range: 摩擦力变化范围（默认 1.5 ~ 3.5）
    :param mass_range: 包裹质量变化范围（默认 0.5 ~ 1.5）
    """

    warm_up_steps: int = 500
    friction_prob: float = 0.05
    mass_prob: float = 0.05
    friction_range: tuple[float, float] = field(default_factory=lambda: (1.5, 3.5))
    mass_range: tuple[float, float] = field(default_factory=lambda: (0.5, 1.5))


class RandomDisturbancePlaybook(MultiWalkerBasePlaybook):
    """
    随机扰动 Playbook：渐进式扰动策略

    训练时：
    - 前 500 步：无扰动，让模型学习基本行走技能
    - 后 500 步：随机扰动，每个 step 都有概率触发摩擦力和质量变化
    """

    def get_events(self) -> list["EventSpec"]:
        """
        获取该 playbook 包含的 events 列表

        随机扰动 playbook 不包含预定义的 events，
        而是在 after_step 中实时随机触发扰动。

        :return: EventSpec 列表（空列表）
        """
        return []

    def after_step(
        self,
        env: "MMARLMultiWalkerEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        Step 后检查是否触发随机扰动

        :param env: MultiWalker 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息，包含 step
        """
        current_step = ctx.get("step", 0)
        p = cast(RandomDisturbanceParams, self.params)

        # ════════════════════════════════════════════════════════════════
        # 阶段 1：预热阶段，不触发扰动
        # ════════════════════════════════════════════════════════════════
        if current_step < p.warm_up_steps:
            return

        # ════════════════════════════════════════════════════════════════
        # 阶段 2：随机扰动阶段
        # ════════════════════════════════════════════════════════════════
        root_env = env.root_env

        # 检查是否触发摩擦力变化
        if random.random() < p.friction_prob:
            new_friction = random.uniform(*p.friction_range)
            # 直接修改所有地面 terrain 的摩擦系数
            if root_env is not None and hasattr(root_env, "terrain"):
                assert root_env.terrain is not None
                for ter in root_env.terrain:
                    ter.fixtures[0].friction = new_friction

        # 检查是否触发质量变化
        if random.random() < p.mass_prob:
            new_mass = random.uniform(*p.mass_range)
            # 直接修改包裹质量
            if (
                root_env is not None
                and hasattr(root_env, "package")
                and root_env.package is not None
            ):
                if hasattr(root_env.package, "mass"):
                    root_env.package.mass = new_mass
                elif hasattr(root_env.package, "fixtures"):
                    # 通过修改密度来改变质量
                    for fixture in root_env.package.fixtures:
                        if hasattr(fixture, "density"):
                            # 计算新的密度（质量 = 密度 * 体积）
                            # 这里简化处理，直接设置一个比例
                            fixture.density = new_mass / 10.0

