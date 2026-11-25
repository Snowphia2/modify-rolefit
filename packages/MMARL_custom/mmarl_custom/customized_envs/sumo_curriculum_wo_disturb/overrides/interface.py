"""
SUMO Curriculum W/O Disturb Interface

继承 SumoTransientInterface，去掉 disturb observation（t_max 和 dt_max）。
保留 phase indicator 和 phase reward。
"""

from typing import TYPE_CHECKING

import numpy as np
import gymnasium as gym

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.core.env import GeneralObsType
from mmarl_custom.customized_envs.sumo_transient.overrides.interface import (
    SumoTransientInterface,
)
from mmarl.framework.envs.sumo.harl.sumo_interface import SumoEnvInterface

if TYPE_CHECKING:
    pass


@override_candidate(SumoEnvInterface)
class SumoWoDisturbInterface(SumoTransientInterface):
    """
    SUMO W/O Disturb 接口

    继承 SumoTransientInterface，覆写观测扩展逻辑：
    - 保留：phase indicator（1 维）和 phase reward
    - 去掉：disturb observation（t_max 和 dt_max）

    注意：虽然不包含 t_max 和 dt_max 观测，但仍需要计算它们用于阶段判定和奖励计算。
    """

    def _extend_observations(
        self,
        obs: list[GeneralObsType],
        t_max: float,
        dt_max: float,
    ) -> list[GeneralObsType]:
        """
        扩展观测空间（W/O Disturb 版本）

        在原始观测后只添加：
        - 阶段编码（0/1/2/-1）

        不包含 t_max 和 dt_max。

        归一化范围：
        - phase: [-1, 2] -> [-0.5, 1.0]
        """
        # 阶段编码归一化：
        #   initializing (-1) -> -0.5
        #   steady (0) -> 0.0
        #   transient (1) -> 0.5
        #   collapse (2) -> 1.0
        phase_normalized = self._current_phase / 2.0

        # 创建扩展向量（只包含 phase，不包含 t_max 和 dt_max）
        extension = np.array(
            [phase_normalized],
            dtype=np.float32,
        )

        # 扩展每个智能体的观测
        extended_obs = []
        for o in obs:
            o_array = np.asarray(o, dtype=np.float32).flatten()
            extended = np.concatenate([o_array, extension])
            extended_obs.append(extended)

        return extended_obs

    def get_single_observation_space(self, agent: str) -> gym.spaces.Box:
        """获取单个智能体的观测空间（W/O Disturb 版本）"""
        # 直接调用 SumoEnvInterface 获取基础观测空间，跳过 SumoTransientInterface 的扩展逻辑
        base_space = super(SumoTransientInterface, self).get_single_observation_space(
            agent
        )

        if not self._extended_obs_enabled:
            return base_space

        # 扩展观测空间：原始维度 + 1 (phase)，不包含 t_max 和 dt_max
        extended_low = np.concatenate(
            [
                base_space.low.flatten(),
                np.array([-0.5], dtype=np.float32),
            ]
        )
        extended_high = np.concatenate(
            [
                base_space.high.flatten(),
                np.array([1.0], dtype=np.float32),
            ]
        )

        return gym.spaces.Box(
            low=extended_low,
            high=extended_high,
            dtype=np.float32,
        )


__all__ = ["SumoWoDisturbInterface"]
