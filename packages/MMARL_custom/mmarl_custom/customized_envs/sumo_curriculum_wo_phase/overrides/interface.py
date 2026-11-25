"""
SUMO Curriculum W/O Phase Interface

继承 SumoTransientInterface，去掉 phase indicator（观测中的 phase 维度）。
保留 t_max 和 dt_max 观测，禁用 phase reward。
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
class SumoWoPhaseInterface(SumoTransientInterface):
    """
    SUMO W/O Phase 接口

    继承 SumoTransientInterface，覆写观测扩展逻辑：
    - 保留：t_max 和 dt_max（2 维）
    - 去掉：phase indicator（观测中的 phase 维度）
    - 禁用：phase reward（通过配置控制）
    """

    def _extend_observations(
        self,
        obs: list[GeneralObsType],
        t_max: float,
        dt_max: float,
    ) -> list[GeneralObsType]:
        """
        扩展观测空间（W/O Phase 版本）

        在原始观测后只添加：
        - 当前最大等待时间（归一化到 [-1, 1]）
        - 等待时间导数（归一化）

        不包含 phase indicator。

        归一化范围：
        - t_max: [0, 300] s -> [-1, 1]（使用 150s 作为中点）
        - dt_max: [-30, 30] s/step -> [-1, 1]（使用 30s/step 作为最大值）
        """
        # 归一化最大等待时间：(t_max - 150) / 150 将 [0, 300] 映射到 [-1, 1]
        t_max_normalized = np.clip((t_max - 150.0) / 150.0, -1.0, 1.0)

        # 归一化导数：dt_max / 30.0 将 [-30, 30] 映射到 [-1, 1]
        dt_max_normalized = np.clip(dt_max / 30.0, -1.0, 1.0)

        # 创建扩展向量（只包含 t_max 和 dt_max，不包含 phase）
        extension = np.array(
            [t_max_normalized, dt_max_normalized],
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
        """获取单个智能体的观测空间（W/O Phase 版本）"""
        # 直接调用 SumoEnvInterface 获取基础观测空间，跳过 SumoTransientInterface 的扩展逻辑
        base_space = super(SumoTransientInterface, self).get_single_observation_space(
            agent
        )

        if not self._extended_obs_enabled:
            return base_space

        # 扩展观测空间：原始维度 + 2 (t_max, dt_max)，不包含 phase
        extended_low = np.concatenate(
            [
                base_space.low.flatten(),
                np.array([-1.0, -1.0], dtype=np.float32),
            ]
        )
        extended_high = np.concatenate(
            [
                base_space.high.flatten(),
                np.array([1.0, 1.0], dtype=np.float32),
            ]
        )

        return gym.spaces.Box(
            low=extended_low,
            high=extended_high,
            dtype=np.float32,
        )


__all__ = ["SumoWoPhaseInterface"]
