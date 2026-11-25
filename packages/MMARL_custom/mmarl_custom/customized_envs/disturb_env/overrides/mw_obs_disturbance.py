"""
MultiWalker 环境：增加摩擦力和包裹质量 Observation

继承自 multiwalker_custom，在 observation 中增加：
- 地面摩擦力：terrain[0].fixtures[0].friction
- 包裹质量：package.mass

通过 override 机制替换默认的 MultiWalkerEnv。
"""

from typing import cast

import Box2D
import numpy as np
from gymnasium import spaces

from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import (
    CustomB2World,
    BipedalWalker as BipedalWalker_base,
    PACKAGE_LENGTH,
    SCALE,
    TERRAIN_STEP,
    TERRAIN_STARTPAD,
    TERRAIN_HEIGHT,
    LEG_H,
    WALKER_SEPERATION,
)
from mmarl.framework.envs.multiwalker.harl.multiwalker_base_env import (
    MultiWalkerEnvBase,
)


class BipedalWalker(BipedalWalker_base):
    """
    自定义 BipedalWalker：增加摩擦力和包裹质量 observation
    """

    def get_observation(self):
        """
        获取 observation，增加摩擦力和包裹质量信息

        原始 observation：24 维（joints, lidar 等）
        新增：2 维（摩擦力 + 包裹质量）
        总计：26 维
        """
        original_obs = super().get_observation()

        # ════════════════════════════════════════════════════════════════
        # 添加摩擦力和包裹质量信息
        # ════════════════════════════════════════════════════════════════
        # 获取地面摩擦力（参考 mw_obs_fric.py:268）
        friction = (
            self.env.terrain[0].fixtures[0].friction
            if self.env.terrain and len(self.env.terrain) > 0
            else 2.5  # 默认值
        )

        # 获取包裹质量（参考 mw_obs_package_mass_stable.py:21）
        package_mass = (
            self.env.package.mass if self.env.package is not None else 1.0  # 默认值
        )

        # 在原始 observation 后添加新信息
        new_state = original_obs + [friction, package_mass]

        return new_state

    @property
    def observation_space(self):
        """
        Observation space：原始 24 维 + 2 维（摩擦力 + 质量）= 26 维
        """
        # 原始 observation space：24 维
        original_obs_space = 24 + 4 + 3
        # 新增：摩擦力 + 包裹质量 = 2 维
        new_obs_space = original_obs_space + 2
        return spaces.Box(
            low=np.float32(-np.inf),
            high=np.float32(np.inf),
            shape=(new_obs_space,),
            dtype=np.float32,
        )


class MultiWalkerEnv(MultiWalkerEnvBase):
    """
    自定义 MultiWalkerEnv：使用自定义的 BipedalWalker
    """

    def setup(self):
        """
        设置环境，使用自定义的 BipedalWalker

        完整覆写父类 setup()，避免 walker 被创建两次。
        """
        # ════════════════════════════════════════════════════════════════
        # 公用部分：初始化 Box2D 世界和基础变量
        # ════════════════════════════════════════════════════════════════
        self.viewer = None
        self.world = cast(CustomB2World, Box2D.b2World())  # type: ignore
        self.terrain = None

        # 计算初始位置
        init_x = TERRAIN_STEP * TERRAIN_STARTPAD / 2
        init_y = TERRAIN_HEIGHT + 2 * LEG_H
        self.start_x = [
            init_x + WALKER_SEPERATION * i * TERRAIN_STEP for i in range(self.n_walkers)
        ]

        # ════════════════════════════════════════════════════════════════
        # 私有部分：使用自定义 BipedalWalker
        # ════════════════════════════════════════════════════════════════
        self.walkers = [
            BipedalWalker(
                self, self.world, init_x=sx, init_y=init_y, seed=self.seed_val
            )
            for sx in self.start_x
        ]
        self.observation_space = [agent.observation_space for agent in self.walkers]
        self.action_space = [agent.action_space for agent in self.walkers]

        # state_space: 26 维/walker（而非父类的 24 维）
        self.state_space = spaces.Box(
            low=-np.float32(np.inf),
            high=+np.float32(np.inf),
            shape=(
                self.n_walkers * 26 + 3,  # 26 维 per walker + 3 维 package
            ),
            dtype=np.float32,
        )

        # ════════════════════════════════════════════════════════════════
        # 公用部分：package 和 shaping 初始化
        # ════════════════════════════════════════════════════════════════
        self.package_scale = self.n_walkers / 1.75
        self.package_length = PACKAGE_LENGTH / SCALE * self.package_scale
        self.prev_shaping = np.zeros(self.n_walkers)
        self.prev_package_shaping = 0.0

