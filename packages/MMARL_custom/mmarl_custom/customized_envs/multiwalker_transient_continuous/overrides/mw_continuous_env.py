"""
MultiWalker 连续暂态环境

支持三种奖励模式（RewardMode 枚举）：
- PETTINGZOO_ORIGINAL: 最原始的 reward（walker shaping + forward）
- STAB_ONLY_TWO_LEVEL: 增加角度奖励（±50 趋势 + -1 绝对值）
- PHASE_REWARD: 阶段化动态奖励

通过 reward_mode 参数在运行时选择，支持消融实验。
"""

from enum import Enum
from typing import Any

import numpy as np

from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import HULL_POLY, SCALE
from mmarl_custom.customized_envs.multiwalker_transient.overrides.mw_transient_env import (
    BipedalWalker,
    MultiWalkerEnv as TransientMultiWalkerEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_reward.overrides.reward import (
    PhaseAdaptiveRewardConfig,
    PhaseAdaptiveRewardShaper,
)


class RewardMode(Enum):
    """奖励模式枚举。"""

    PETTINGZOO_ORIGINAL = "pettingzoo_original"
    STAB_ONLY_TWO_LEVEL = "stab_only_two_level"
    PHASE_REWARD = "phase_reward"


class MultiWalkerEnv(TransientMultiWalkerEnv):
    """带 RewardMode 和责任惩罚开关的连续暂态环境。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        reward_mode_str = kwargs.pop("reward_mode", "phase_reward")
        self.reward_mode = RewardMode(reward_mode_str)
        self.responsibility_penalty_enabled = kwargs.pop(
            "responsibility_penalty_enabled", False
        )
        self.responsibility_penalty_value = kwargs.pop(
            "responsibility_penalty_value", 0.2
        )
        self.responsibility_grace_steps = kwargs.pop(
            "responsibility_grace_steps", 10
        )
        self.responsibility_margin_ratio = kwargs.pop(
            "responsibility_margin_ratio", 0.0
        )
        reward_config_raw = kwargs.pop("reward_config", None)

        super().__init__(*args, **kwargs)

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

        self.responsibility_violation_steps = np.zeros(self.n_walkers, dtype=np.int32)
        self._walker_hull_local_vertices = [
            (x / SCALE, y / SCALE) for x, y in HULL_POLY
        ]

    def reset(self):
        """重置环境并清空责任惩罚计数器。"""
        self.responsibility_violation_steps.fill(0)
        return super().reset()

    def _compute_extra_rewards(self) -> float | np.ndarray:
        """根据 reward_mode 选择额外奖励，并叠加责任惩罚。"""
        if self.reward_mode == RewardMode.PETTINGZOO_ORIGINAL:
            extra_rewards: float | np.ndarray = 0.0
        elif self.reward_mode == RewardMode.STAB_ONLY_TWO_LEVEL:
            extra_rewards = self._compute_angle_rewards()
        else:
            extra_rewards = self._compute_phase_adaptive_reward()

        responsibility_penalties = self._compute_responsibility_penalties()
        if isinstance(extra_rewards, np.ndarray):
            return extra_rewards + responsibility_penalties
        return responsibility_penalties + float(extra_rewards)

    def _compute_angle_rewards(self) -> float:
        """复刻原始 angle reward。"""
        assert self.package is not None

        pkg_angle_delta = abs(self.previous_pkg_angle - self.package.angle)
        if abs(self.previous_pkg_angle) > abs(self.package.angle):
            trend_reward = 50 * pkg_angle_delta
            self.rewards_group[:, 2] += 50 * pkg_angle_delta
        else:
            trend_reward = -50 * pkg_angle_delta
            self.rewards_group[:, 2] -= 50 * pkg_angle_delta
        self.previous_pkg_angle = self.package.angle

        pkg_angle = self.package.angle
        angle_penalty = -abs(pkg_angle) * 1
        self.rewards_group[:, 3] += -abs(pkg_angle) * 1

        return trend_reward + angle_penalty

    def _compute_phase_adaptive_reward(self) -> float:
        """计算阶段化动态奖励。"""
        if self.reward_shaper is None:
            return 0.0

        return self.reward_shaper.compute(
            self.system_phase_code,
            self.angle_history,
            self.velocity_history,
        )

    def _compute_responsibility_penalties(self) -> np.ndarray:
        """对整个人完全离开 package 横向范围的 walker 施加惩罚。"""
        penalties = np.zeros(self.n_walkers)
        if not self.responsibility_penalty_enabled or self.package is None:
            return penalties

        half_span = self.package_length / 2.0
        margin = self.package_length * self.responsibility_margin_ratio
        package_left = self.package.position.x - half_span - margin
        package_right = self.package.position.x + half_span + margin

        for idx in range(self.n_walkers):
            walker_bounds = self._get_walker_horizontal_bounds(idx)
            if walker_bounds is None:
                self.responsibility_violation_steps[idx] = 0
                continue

            walker_left, walker_right = walker_bounds
            fully_outside = walker_right < package_left or walker_left > package_right
            if fully_outside:
                self.responsibility_violation_steps[idx] += 1
                if (
                    self.responsibility_violation_steps[idx]
                    > self.responsibility_grace_steps
                ):
                    penalties[idx] -= self.responsibility_penalty_value
            else:
                self.responsibility_violation_steps[idx] = 0

        return penalties

    def _get_walker_horizontal_bounds(self, idx: int) -> tuple[float, float] | None:
        """计算 walker hull 在世界坐标系中的横向包围盒。"""
        hull = self.walkers[idx].hull
        if hull is None:
            return None

        world_xs = [
            hull.GetWorldPoint(vertex)[0] for vertex in self._walker_hull_local_vertices
        ]
        return min(world_xs), max(world_xs)


__all__ = ["MultiWalkerEnv", "BipedalWalker", "RewardMode"]
