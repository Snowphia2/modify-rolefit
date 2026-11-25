"""
斜坡地形：无 Outage 连续暂态环境

在 MultiWalkerEnv（含 RewardMode）基础上：
- 移除 outage_status one-hot 观测维度
- 保留：weight_norm + vel_norm + acc_norm + phase = 4 维扩展观测
- 最终观测维度：24 (原始) + 7 (邻居) + 4 (扩展) = 35 维
"""

from enum import Enum
from typing import Any, cast

import numpy as np
from gymnasium import spaces

# 继承 multiwalker_transient 的环境（包含稳态判定和扩展观测）
from mmarl_custom.customized_envs.multiwalker_transient.overrides.mw_transient_env import (
    MultiWalkerEnv as TransientMultiWalkerEnv,
    BipedalWalker as TransientBipedalWalker,
)
# 使用 slope 专用的阶段化奖励整形器
from .reward import (
    PhaseAdaptiveRewardShaper,
    PhaseAdaptiveRewardConfig,
)


# ════════════════════════════════════════════════════════════════
# RewardMode 枚举：三种奖励计算策略
# ════════════════════════════════════════════════════════════════


class RewardMode(Enum):
    """
    奖励模式枚举

    - PETTINGZOO_ORIGINAL: 最原始的 reward（walker shaping + forward）
    - STAB_ONLY_TWO_LEVEL: 增加角度奖励（±50 趋势 + -1 绝对值）
    - PHASE_REWARD: 阶段化动态奖励
    """

    PETTINGZOO_ORIGINAL = "pettingzoo_original"
    STAB_ONLY_TWO_LEVEL = "stab_only_two_level"
    PHASE_REWARD = "phase_reward"


# ════════════════════════════════════════════════════════════════
# MultiWalkerEnv: 带 RewardMode 的环境
# ════════════════════════════════════════════════════════════════


class MultiWalkerEnv(TransientMultiWalkerEnv):
    """
    MultiWalker 连续暂态环境

    在 TransientMultiWalkerEnv 基础上：
    - 支持三种奖励模式（通过 reward_mode 参数选择）
    - 将奖励计算逻辑拆分为独立方法（Strategy 模式）
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        初始化环境

        :param reward_mode: 奖励模式（str），默认 "phase_reward"
        :param reward_config: 阶段化奖励配置（仅 PHASE_REWARD 模式使用）
        """
        # ════════════════════════════════════════════════════════════════
        # 提取奖励模式
        # ════════════════════════════════════════════════════════════════
        reward_mode_str = kwargs.pop("reward_mode", "phase_reward")
        self.reward_mode = RewardMode(reward_mode_str)

        # 提取奖励配置（如果有）
        reward_config_raw = kwargs.pop("reward_config", None)

        # 调用父类初始化
        super().__init__(*args, **kwargs)

        # ════════════════════════════════════════════════════════════════
        # 创建阶段化奖励整形器（仅 PHASE_REWARD 模式需要）
        # ════════════════════════════════════════════════════════════════
        if self.reward_mode == RewardMode.PHASE_REWARD:
            if reward_config_raw is None:
                reward_config = PhaseAdaptiveRewardConfig()
            elif isinstance(reward_config_raw, dict):
                reward_config = PhaseAdaptiveRewardConfig(**reward_config_raw)
            elif isinstance(reward_config_raw, PhaseAdaptiveRewardConfig):
                reward_config = reward_config_raw
            else:
                raise ValueError(
                    f"Invalid reward_config type: {type(reward_config_raw)}"
                )
            self.reward_shaper = PhaseAdaptiveRewardShaper(reward_config)
        else:
            self.reward_shaper = None

    def _compute_extra_rewards(self) -> float:
        """
        Hook：根据 reward_mode 选择额外奖励策略

        覆写父类方法，根据 reward_mode 选择不同的奖励计算策略：
        - PETTINGZOO_ORIGINAL: 返回 0（禁用角度奖励）
        - STAB_ONLY_TWO_LEVEL: 角度趋势奖励 + 角度绝对值惩罚
        - PHASE_REWARD: 阶段化动态奖励
        """
        if self.reward_mode == RewardMode.PETTINGZOO_ORIGINAL:
            # 禁用角度奖励（返回 0，覆盖父类的默认角度奖励）
            return 0.0
        elif self.reward_mode == RewardMode.STAB_ONLY_TWO_LEVEL:
            # 角度趋势奖励 + 角度绝对值惩罚（复用父类逻辑）
            return self._compute_angle_rewards()
        else:  # PHASE_REWARD
            # 阶段化动态奖励
            return self._compute_phase_adaptive_reward()

    def _compute_angle_rewards(self) -> float:
        """
        计算角度奖励（STAB_ONLY_TWO_LEVEL 模式）

        复刻 multiwalker_custom.py 的角度奖励逻辑：
        - 角度趋势奖励：±50 * delta
        - 角度绝对值惩罚：-1 * |angle|

        注意：此方法会更新 rewards_group，与父类的 _compute_extra_rewards 保持一致。
        """
        assert self.package is not None

        # 角度趋势奖励
        pkg_angle_delta = abs(self.previous_pkg_angle - self.package.angle)
        if abs(self.previous_pkg_angle) > abs(self.package.angle):
            trend_reward = 50 * pkg_angle_delta
            self.rewards_group[:, 2] += 50 * pkg_angle_delta
        else:
            trend_reward = -50 * pkg_angle_delta
            self.rewards_group[:, 2] -= 50 * pkg_angle_delta
        self.previous_pkg_angle = self.package.angle

        # 角度绝对值惩罚
        pkg_angle = self.package.angle
        angle_penalty = -abs(pkg_angle) * 1
        self.rewards_group[:, 3] += -abs(pkg_angle) * 1

        return trend_reward + angle_penalty

    def _compute_phase_adaptive_reward(self) -> float:
        """
        计算阶段化动态奖励（PHASE_REWARD 模式）

        使用 PhaseAdaptiveRewardShaper 根据系统阶段计算奖励。
        """
        if self.reward_shaper is None:
            return 0.0

        return self.reward_shaper.compute(
            self.system_phase_code,
            self.angle_history,
            self.velocity_history,
        )


# ════════════════════════════════════════════════════════════════
# BipedalWalker: 无 Outage Observation
# ════════════════════════════════════════════════════════════════


class NoOutageBipedalWalker(TransientBipedalWalker):
    """
    无 Outage Observation 的 BipedalWalker

    原始观测：31 维（24 + 4 + 3）
    新增维度（追加到末尾，不含 outage）：
    - package_weight_normalized：1 维
    - package_angle_velocity_norm：1 维
    - package_angle_acceleration_norm：1 维
    - system_phase_encoded：1 维（0/1/2）

    总维度：35 维（24 + 7 + 4）
    """

    def get_observation(self):
        """
        获取 observation，根据 baseline_compatible_obs 决定是否追加新维度

        注意：此方法返回的是 walker 自身的观测（24 维），
        在 scroll_subroutine() 中会添加邻居信息（7 维），
        所以最终观测维度是 24 + 7 + 新增维度 = 31 + 新增维度

        :return: 扩展后的观测向量（24 维或 24 + 新增维度）
        """
        # ════════════════════════════════════════════════════════════════
        # Baseline 兼容模式：如果启用，调用父类的 baseline 模式
        # ════════════════════════════════════════════════════════════════
        if self.env.baseline_compatible_obs:
            # 调用父类的 baseline 模式（返回原始 24 维）
            from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import (
                BipedalWalker as BipedalWalker_base,
            )

            return BipedalWalker_base.get_observation(self)

        # ════════════════════════════════════════════════════════════════
        # 获取父类观测（包含 outage），然后移除 outage 维度
        # ════════════════════════════════════════════════════════════════
        parent_obs = super().get_observation()
        parent_obs_array = np.array(parent_obs)

        # 父类观测维度：24 (原始) + 1 (weight) + N (outage) + 3 (vel/acc/phase)
        # 我们需要移除 outage 维度（N 维）
        n_walkers = self.env.n_walkers
        original_dim = 24
        weight_dim = 1
        outage_dim = n_walkers
        # 提取各部分
        original_part = parent_obs_array[:original_dim]
        weight_part = parent_obs_array[original_dim : original_dim + weight_dim]
        # 跳过 outage 部分
        vel_acc_phase_part = parent_obs_array[original_dim + weight_dim + outage_dim :]

        # 重新拼接（不含 outage）
        new_obs = np.concatenate([original_part, weight_part, vel_acc_phase_part])

        # 维度验证
        # get_observation() 返回的维度：24 (原始) + 1 (weight) + 3 (vel/acc/phase)
        # 在 scroll_subroutine() 中会添加 7 维邻居信息，最终是 31 + 1 + 3 = 35
        expected_dim = 24 + 1 + 3
        assert len(new_obs) == expected_dim, (
            f"Observation dimension mismatch: expected {expected_dim} "
            f"(24 original + 1 weight + 3 vel/acc/phase), "
            f"got {len(new_obs)}"
        )

        return new_obs.tolist()  # 转换为列表，保持与父类返回类型一致

    @property
    def observation_space(self):
        """
        Observation space：根据 baseline_compatible_obs 返回正确的维度

        注意：这是最终观测的维度（包含邻居信息）。
        - Baseline 模式：31 维（24 原始 + 7 邻居）
        - No Outage 模式：35 维（24 原始 + 7 邻居 + 1 weight + 3 vel/acc/phase）
        """
        # ════════════════════════════════════════════════════════════════
        # Baseline 兼容模式：返回原始 31 维
        # ════════════════════════════════════════════════════════════════
        if self.env.baseline_compatible_obs:
            dim = 24 + 7  # 24 原始 + 7 邻居
        else:
            # 最终观测维度（包含邻居信息）
            dim = 24 + 7 + 1 + 3  # 24 原始 + 7 邻居 + 1 weight + 3 vel/acc/phase

        return spaces.Box(
            low=np.float32(-np.inf),
            high=np.float32(np.inf),
            shape=(dim,),
            dtype=np.float32,
        )


# ════════════════════════════════════════════════════════════════
# MultiWalkerEnv: 无 Outage Observation
# ════════════════════════════════════════════════════════════════


class NoOutageMultiWalkerEnv(MultiWalkerEnv):
    """
    无 Outage Observation 的 MultiWalkerEnv

    在 MultiWalkerEnv 基础上：
    - 使用 NoOutageBipedalWalker（移除 outage one-hot 维度）
    - 保留 outage_status 和 outage_reduction 状态变量（用于兼容，但不影响观测）
    """

    def setup(self):
        """
        设置环境，使用自定义的 NoOutageBipedalWalker

        完整覆写父类 setup()，避免 walker 被创建两次。
        """
        from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import (
            CustomB2World,
            TERRAIN_STEP,
            TERRAIN_STARTPAD,
            TERRAIN_HEIGHT,
            WALKER_SEPERATION,
            LEG_H,
            PACKAGE_LENGTH,
            SCALE,
        )
        import Box2D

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
        # 私有部分：使用自定义 NoOutageBipedalWalker
        # ════════════════════════════════════════════════════════════════
        self.walkers = [
            NoOutageBipedalWalker(
                self, self.world, init_x=sx, init_y=init_y, seed=self.seed_val
            )
            for sx in self.start_x
        ]
        self.observation_space = [agent.observation_space for agent in self.walkers]
        self.action_space = [agent.action_space for agent in self.walkers]

        # state_space 维度更新
        # 注意：state() 方法使用 get_last_obs()，它返回的是 walker.get_observation() 的结果
        # Baseline 模式：get_observation() 返回 24 维，state_space = n_walkers * 24 + 3 (package)
        # No Outage 模式：get_observation() 返回 28 维，state_space = n_walkers * 28 + 3 (package)
        if self.baseline_compatible_obs:
            walker_obs_dim = 24  # get_observation() 返回的维度（Baseline 模式）
        else:
            walker_obs_dim = (
                24 + 1 + 3
            )  # get_observation() 返回的维度（No Outage 模式）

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


__all__ = [
    "RewardMode",
    "MultiWalkerEnv",
    "NoOutageMultiWalkerEnv",
    "NoOutageBipedalWalker",
]
