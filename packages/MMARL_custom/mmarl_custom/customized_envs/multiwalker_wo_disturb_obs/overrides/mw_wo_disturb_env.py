"""
MultiWalker W/O Disturb Obs 环境

继承 MultiWalkerEnv（来自 mw_continuous_env），覆写 BipedalWalker 的观测逻辑：
- 保留：零一二阶观测（vel/acc/phase）
- 去掉：weight obs、outage one-hot obs

观测维度：34 维（31 原始 + 3 vel/acc/phase）
"""

from typing import cast

import numpy as np
from gymnasium import spaces
import Box2D

from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import (
    CustomB2World,
    TERRAIN_STEP,
    TERRAIN_STARTPAD,
    TERRAIN_HEIGHT,
    LEG_H,
    WALKER_SEPERATION,
    PACKAGE_LENGTH,
    SCALE,
)

# ════════════════════════════════════════════════════════════════
# 继承 continuous 环境（包含 RewardMode 和阶段化奖励）
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.mw_continuous_env import (
    MultiWalkerEnv as ContinuousMultiWalkerEnv,
    BipedalWalker as ContinuousBipedalWalker,
    RewardMode,
)

# 导入基类（用于 super() 调用）
from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import (
    BipedalWalker as BipedalWalker_base,
)


# ════════════════════════════════════════════════════════════════
# BipedalWalker: 覆写观测逻辑（去掉 weight 和 one-hot）
# ════════════════════════════════════════════════════════════════


class BipedalWalker(ContinuousBipedalWalker):
    """
    自定义 BipedalWalker：精简扩展观测空间

    原始观测：31 维（24 + 7 邻居）
    新增维度（追加到末尾）：
    - package_angle_velocity_norm：1 维
    - package_angle_acceleration_norm：1 维
    - system_phase_encoded：1 维（0/1/2）

    总维度：34 维（31 + 3）
    注意：不包含 weight 和 outage one-hot
    """

    def get_observation(self):
        """
        获取 observation，只追加 vel/acc/phase（3 维）

        注意：此方法返回的是 walker 自身的观测（24 维），
        在 scroll_subroutine() 中会添加邻居信息（7 维），
        所以最终观测维度是 24 + 7 + 3 = 34 维

        :return: 扩展后的观测向量（24 + 3 = 27 维）
        """
        # 原始 24 维（walker 自身状态）
        # 注意：这里直接调用基类（BipedalWalker_base）的 get_observation，
        # 跳过 ContinuousBipedalWalker 和 transient 的 BipedalWalker，
        # 直接获取原始 24 维观测，避免包含 weight 和 one-hot
        original_obs = BipedalWalker_base.get_observation(self)

        # ════════════════════════════════════════════════════════════════
        # 只追加 vel/acc/phase（3 维），不包含 weight 和 one-hot
        # ════════════════════════════════════════════════════════════════
        # 角速度归一化（rad/s → 归一化）
        # 假设角速度范围 [-2π, 2π] rad/s
        vel_norm = np.clip(
            self.env.package_angle_velocity / (2 * np.pi), -1.0, 1.0
        )

        # 角加速度归一化（rad/s² → 归一化）
        # 假设角加速度范围 [-4π, 4π] rad/s²
        acc_norm = np.clip(
            self.env.package_angle_acceleration / (4 * np.pi), -1.0, 1.0
        )

        # 系统阶段编码（0=steady, 1=transient, 2=collapse）
        phase = float(self.env.system_phase_code)

        # 拼接新维度
        # original_obs 是列表，需要转换为 numpy array
        original_obs_array = np.array(original_obs)
        new_obs = np.concatenate(
            [
                original_obs_array,
                [vel_norm, acc_norm, phase],
            ]
        )

        # 维度验证
        # get_observation() 返回的维度：24 (原始) + 3 (vel/acc/phase)
        # 在 scroll_subroutine() 中会添加 7 维邻居信息，最终是 31 + 3 = 34
        expected_dim = 24 + 3
        assert len(new_obs) == expected_dim, (
            f"Observation dimension mismatch: expected {expected_dim} "
            f"(24 original + 3 vel/acc/phase), got {len(new_obs)}"
        )

        return new_obs.tolist()  # 转换为列表，保持与父类返回类型一致

    @property
    def observation_space(self):
        """
        Observation space：返回精简扩展观测的维度

        注意：这是最终观测的维度（包含邻居信息）。
        - W/O Disturb Obs 模式：34 维（24 原始 + 7 邻居 + 3 vel/acc/phase）
        """
        # 最终观测维度（包含邻居信息）
        dim = 24 + 7 + 3  # 24 原始 + 7 邻居 + 3 vel/acc/phase

        return spaces.Box(
            low=np.float32(-np.inf),
            high=np.float32(np.inf),
            shape=(dim,),
            dtype=np.float32,
        )


# ════════════════════════════════════════════════════════════════
# MultiWalkerEnv: 继承 continuous 环境（保持 RewardMode 和奖励逻辑）
# ════════════════════════════════════════════════════════════════


class MultiWalkerEnv(ContinuousMultiWalkerEnv):
    """
    MultiWalker W/O Disturb Obs 环境

    在 ContinuousMultiWalkerEnv 基础上：
    - 使用精简的 BipedalWalker（去掉 weight 和 one-hot obs）
    - 保持 RewardMode 和阶段化奖励逻辑不变
    - 保持课程学习配置不变
    """

    def setup(self):
        """
        设置环境，使用精简的 BipedalWalker

        覆写父类方法，确保使用我们的 BipedalWalker 类。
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
            init_x + WALKER_SEPERATION * i * TERRAIN_STEP
            for i in range(self.n_walkers)
        ]

        # ════════════════════════════════════════════════════════════════
        # 私有部分：使用精简的 BipedalWalker（去掉 weight 和 one-hot）
        # ════════════════════════════════════════════════════════════════
        self.walkers = [
            BipedalWalker(
                self, self.world, init_x=sx, init_y=init_y, seed=self.seed_val
            )
            for sx in self.start_x
        ]
        self.observation_space = [agent.observation_space for agent in self.walkers]
        self.action_space = [agent.action_space for agent in self.walkers]

        # state_space 维度更新
        # 注意：state() 方法使用 get_last_obs()，它返回的是 walker.get_observation() 的结果
        # W/O Disturb Obs 模式：get_observation() 返回 27 维，state_space = n_walkers * 27 + 3 (package)
        walker_obs_dim = 24 + 3  # get_observation() 返回的维度（W/O Disturb Obs 模式）

        self.state_space = spaces.Box(
            low=-np.float32(np.inf),
            high=+np.float32(np.inf),
            shape=(
                self.n_walkers * walker_obs_dim + 3,  # 3 维 package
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

        # 验证观测空间维度
        for i, walker in enumerate(self.walkers):
            obs_dim = walker.observation_space.shape[0]
            assert obs_dim == 34, (
                f"Walker {i} observation space dimension mismatch: "
                f"expected 34, got {obs_dim}"
            )


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = ["MultiWalkerEnv", "BipedalWalker", "RewardMode"]
