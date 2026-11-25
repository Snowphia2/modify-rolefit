"""
MAPDN Curriculum W/O Transient Obs Interface

继承 MapdnTransientCurriculumInterface，去掉暂态观测（voltage 和 dv）。
保留 phase indicator 和 phase reward。
"""

from typing import TYPE_CHECKING

import numpy as np
import gymnasium as gym

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.core.env import GeneralObsType
from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides.interface import (
    MapdnTransientCurriculumInterface,
)
from mmarl_custom.customized_envs.mapdn_transient.overrides.interface import (
    MapdnTransientInterface,
)
from mmarl.framework.envs.mapdn.harl.mapdn_interface import MapdnEnvInterface


if TYPE_CHECKING:
    pass


@override_candidate(MapdnEnvInterface)
class MapdnWoTransientObsInterface(MapdnTransientCurriculumInterface):
    """
    MAPDN W/O Transient Obs 接口

    继承 MapdnTransientCurriculumInterface，覆写观测扩展逻辑：
    - 保留：phase indicator（1 维）+ phase reward + outage one-hot（6 维）
    - 去掉：voltage 和 dv 观测（2 维）

    注意：虽然不包含 voltage 和 dv 观测，但仍需要计算它们用于阶段判定和奖励计算。
    """

    def _extend_observations(
        self,
        obs: list[GeneralObsType],
        voltage: float,
        dv: float,
    ) -> list[GeneralObsType]:
        """
        扩展观测空间（W/O Transient Obs 版本）

        在原始观测后只添加：
        - 阶段编码（0/1/2/-1）

        不包含 voltage 和 dv。

        归一化范围：
        - phase: [-1, 2] -> [-0.5, 1.0]
        """
        # 阶段编码归一化：
        #   initializing (-1) -> -0.5
        #   steady (0) -> 0.0
        #   transient (1) -> 0.5
        #   collapse (2) -> 1.0
        phase_normalized = self._current_phase / 2.0

        # 创建扩展向量（只包含 phase，不包含 voltage 和 dv）
        extension = np.array(
            [phase_normalized],
            dtype=np.float32,
        )

        # 追加 outage one-hot（6 维）
        outage_one_hot = self._outage_status.astype(np.float32)

        # 扩展每个智能体的观测
        extended_obs = []
        for o in obs:
            o_array = np.asarray(o, dtype=np.float32).flatten()
            extended = np.concatenate([o_array, extension, outage_one_hot])
            extended_obs.append(extended)

        return extended_obs

    def get_single_observation_space(self, agent: str) -> gym.spaces.Box:
        """获取单个智能体的观测空间（W/O Transient Obs 版本）"""
        # 直接调用 MapdnEnvInterface 获取基础观测空间，跳过所有父类的扩展逻辑
        base_space = super(
            MapdnTransientInterface, self
        ).get_single_observation_space(agent)

        if not self._extended_obs_enabled:
            return base_space

        # 扩展观测空间：原始维度 + 1 (phase) + 6 (outage one-hot) = +7
        extended_low = np.concatenate(
            [
                base_space.low.flatten(),
                np.array([-0.5], dtype=np.float32),  # phase
                np.array([0.0] * 6, dtype=np.float32),  # outage one-hot 范围 [0, 1]
            ]
        )
        extended_high = np.concatenate(
            [
                base_space.high.flatten(),
                np.array([1.0], dtype=np.float32),  # phase
                np.array([1.0] * 6, dtype=np.float32),
            ]
        )

        return gym.spaces.Box(
            low=extended_low,
            high=extended_high,
            dtype=np.float32,
        )


__all__ = ["MapdnWoTransientObsInterface"]
