"""
MultiWalker 环境基类（模板方法版本）

继承 multiwalker_custom.py，保留所有 custom 功能（角度奖励等），
重构 scroll_subroutine 为模板方法，提供可扩展的 hook 机制。

子类可以通过覆写 hook 方法自定义行为，而无需覆写整个 scroll_subroutine。
"""

from typing import final
import numpy as np

# 继承 multiwalker_custom（保留角度奖励等功能）
from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import (
    MultiWalkerEnv as MultiWalkerEnvCustom,
    SCALE,
    VIEWPORT_W,
    WALKER_SEPERATION,
    TERRAIN_STEP,
    TERRAIN_GRASS,
)


class MultiWalkerEnvBase(MultiWalkerEnvCustom):
    """
    MultiWalker 环境基类（模板方法版本）

    scroll_subroutine 被拆分为多个 hook 方法，子类可选择性覆写。

    ════════════════════════════════════════════════════════════════
    模板方法设计：
    - @final scroll_subroutine()：禁止覆写，统一调用流程
    - _update_dynamics()：更新状态（如角速度、角加速度）
    - _compute_observations()：计算观测
    - _compute_base_rewards()：计算基础奖励（walker shaping + forward）
    - _compute_extra_rewards()：计算额外奖励（默认角度奖励，主要扩展点）
    - _compute_scroll()：计算视口滚动
    - _compute_termination()：计算终止条件
    - _on_custom_hook()：通用扩展插槽
    ════════════════════════════════════════════════════════════════
    """

    @final
    def scroll_subroutine(self):
        """
        模板方法：计算观测、奖励和终止条件

        ════════════════════════════════════════════════════════════════
        [FINAL] 此方法被标记为 final，禁止子类覆写。

        如需自定义行为，请覆写以下 hook 方法：
        - _update_dynamics()        : 更新状态（如角动力学）
        - _compute_observations()   : 计算观测
        - _compute_base_rewards()   : 计算基础奖励
        - _compute_extra_rewards()  : 计算额外奖励（主要扩展点）
        - _compute_scroll()         : 计算视口滚动
        - _compute_termination()    : 计算终止条件
        - _on_custom_hook()         : 通用扩展插槽
        ════════════════════════════════════════════════════════════════
        """
        # 初始化 rewards_group（调试数组）
        self.rewards_group = np.zeros((self.n_walkers, 4))

        # 1. 状态更新
        self._update_dynamics()

        # 2. 观测计算
        xpos, obs = self._compute_observations()

        # 3. 奖励计算（分离 base 和 extra）
        rewards = self._compute_base_rewards(obs)
        extra_rewards = self._compute_extra_rewards()
        if isinstance(extra_rewards, (int, float)):
            rewards += extra_rewards
        else:
            rewards += extra_rewards

        # 4. 视口滚动
        self._compute_scroll(xpos)

        # 5. 终止条件
        done, rewards = self._compute_termination(rewards)

        # 6. 自定义扩展
        self._on_custom_hook()

        return rewards, done, obs

    # ════════════════════════════════════════════════════════════════
    # Hook 方法：子类可选覆写
    # ════════════════════════════════════════════════════════════════

    def _update_dynamics(self) -> None:
        """
        Hook：更新状态（如角速度、角加速度）

        默认无操作，子类可覆写以添加状态更新逻辑。
        例如：计算角速度、角加速度、更新历史窗口等。
        """
        pass

    def _compute_observations(self) -> tuple[np.ndarray, list]:
        """
        Hook：计算观测，返回 (xpos, obs)

        默认实现：原 scroll_subroutine 的观测计算逻辑。
        子类可覆写以扩展观测空间（如添加 weight、outage 等）。
        """
        xpos = np.zeros(self.n_walkers)
        obs = []

        assert self.package is not None

        for i in range(self.n_walkers):
            if self.walkers[i].hull is None:
                obs.append(np.zeros_like(self.observation_space[i].low))
                continue

            walker_i_hull = self.walkers[i].hull
            assert walker_i_hull is not None
            pos = walker_i_hull.position
            x, y = pos.x, pos.y
            xpos[i] = x

            walker_obs = self.walkers[i].get_observation()
            neighbor_obs = []
            for j in [i - 1, i + 1]:
                # if no neighbor (for edge walkers)
                if j < 0 or j == self.n_walkers or self.walkers[j].hull is None:
                    neighbor_obs.append(0.0)
                    neighbor_obs.append(0.0)
                else:
                    walker_j_hull = self.walkers[j].hull
                    assert walker_j_hull is not None
                    xm = (walker_j_hull.position.x - x) / self.package_length
                    ym = (walker_j_hull.position.y - y) / self.package_length
                    neighbor_obs.append(self.np_random.normal(xm, self.position_noise))
                    neighbor_obs.append(self.np_random.normal(ym, self.position_noise))
            xd = (self.package.position.x - x) / self.package_length
            yd = (self.package.position.y - y) / self.package_length
            neighbor_obs.append(self.np_random.normal(xd, self.position_noise))
            neighbor_obs.append(self.np_random.normal(yd, self.position_noise))
            neighbor_obs.append(
                self.np_random.normal(self.package.angle, self.angle_noise)
            )
            obs.append(np.array(walker_obs + neighbor_obs))

        return xpos, obs

    def _compute_base_rewards(self, obs: list) -> np.ndarray:
        """
        Hook：计算基础奖励（walker shaping + forward）

        默认实现：原 scroll_subroutine 的基础奖励逻辑。
        包括：
        - Walker shaping: -5.0 * abs(walker_obs[0])
        - Package shaping: forward_reward * 130 * package.position.x / SCALE

        注意：角度奖励已移到 _compute_extra_rewards()，以便子类可以选择性禁用。

        子类通常不需要覆写此方法，除非需要完全替换基础奖励逻辑。

        注意：rewards_group 已在模板方法开始时初始化，此处无需再次初始化。
        """
        rewards = np.zeros(self.n_walkers)

        assert self.package is not None

        # Walker shaping 奖励
        for i in range(self.n_walkers):
            if self.walkers[i].hull is None:
                continue
            walker_obs = obs[i]
            shaping = -5.0 * abs(walker_obs[0])
            rewards[i] = shaping - self.prev_shaping[i]
            self.rewards_group[i, 0] = shaping - self.prev_shaping[i]
            self.prev_shaping[i] = shaping

        # Package shaping 奖励
        package_shaping = self.forward_reward * 130 * self.package.position.x / SCALE
        rewards += package_shaping - self.prev_package_shaping
        self.rewards_group[:, 1] += package_shaping - self.prev_package_shaping
        self.prev_package_shaping = package_shaping

        return rewards

    def _compute_extra_rewards(self) -> np.ndarray | float:
        """
        Hook：计算额外奖励（主要扩展点）

        默认实现：包含角度奖励（保持 multiwalker_custom 的向后兼容性）。
        - 角度趋势奖励: ±50 * pkg_angle_delta
        - 角度绝对值惩罚: -abs(pkg_angle) * 1

        子类覆写此方法来自定义奖励逻辑。
        例如：返回 0 以禁用角度奖励（PETTINGZOO_ORIGINAL 模式）。

        返回值可以是标量（广播到所有 walker）或数组（每个 walker 一个值）。
        """
        assert self.package is not None

        # 角度趋势奖励
        pkg_angle_delta = abs(self.previous_pkg_angle - self.package.angle)
        if abs(self.previous_pkg_angle) > abs(self.package.angle):
            angle_reward = 50 * pkg_angle_delta
            self.rewards_group[:, 2] += 50 * pkg_angle_delta
        else:
            angle_reward = -50 * pkg_angle_delta
            self.rewards_group[:, 2] -= 50 * pkg_angle_delta
        self.previous_pkg_angle = self.package.angle

        # 角度绝对值惩罚
        pkg_angle = self.package.angle
        angle_penalty = -abs(pkg_angle) * 1
        self.rewards_group[:, 3] += -abs(pkg_angle) * 1

        return angle_reward + angle_penalty

    def _compute_scroll(self, xpos: np.ndarray) -> None:
        """
        Hook：计算视口滚动

        默认实现：原 scroll_subroutine 的视口计算逻辑。
        子类通常不需要覆写此方法。
        """
        self.scroll = (
            xpos.mean()
            - VIEWPORT_W / SCALE / 5
            - (self.n_walkers - 1) * WALKER_SEPERATION * TERRAIN_STEP
        )

    def _compute_termination(self, rewards: np.ndarray) -> tuple[list, np.ndarray]:
        """
        Hook：计算终止条件，返回 (done, rewards)

        默认实现：原 scroll_subroutine 的终止条件逻辑。
        子类通常不需要覆写此方法。
        """
        assert self.package is not None
        done = [False] * self.n_walkers

        for i, (fallen, walker) in enumerate(zip(self.fallen_walkers, self.walkers)):
            if fallen:
                rewards[i] += self.fall_reward
                if self.remove_on_fall:
                    walker._destroy()
                if not self.terminate_on_fall:
                    rewards[i] += self.terminate_reward
                done[i] = True

        if (
            (self.terminate_on_fall and np.sum(self.fallen_walkers) > 0)
            or self.game_over
            or self.package.position.x < 0
        ):
            rewards += self.terminate_reward
            done = [True] * self.n_walkers
        elif (
            self.package.position.x
            > (self.terrain_length - TERRAIN_GRASS) * TERRAIN_STEP
        ):
            done = [True] * self.n_walkers

        return done, rewards

    def _on_custom_hook(self) -> None:
        """
        Hook：通用扩展插槽

        用于未来任何特殊需求，在所有计算完成后调用。
        默认无操作，子类可覆写以实现自定义逻辑。
        """
        pass
