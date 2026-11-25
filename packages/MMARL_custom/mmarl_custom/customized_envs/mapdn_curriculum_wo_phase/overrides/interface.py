"""
MAPDN Curriculum W/O Phase Interface

继承 MapdnTransientCurriculumInterface，去掉 phase indicator（观测中的 phase 维度）。
保留 voltage 和 dv 观测，禁用 phase reward。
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
class MapdnWoPhaseInterface(MapdnTransientCurriculumInterface):
    """
    MAPDN W/O Phase 接口

    继承 MapdnTransientCurriculumInterface，覆写观测扩展逻辑：
    - 保留：voltage 和 dv（2 维）+ outage one-hot（6 维）
    - 去掉：phase indicator（观测中的 phase 维度）
    - 禁用：phase reward（通过配置控制）
    """

    def _extend_observations(
        self,
        obs: list[GeneralObsType],
        voltage: float,
        dv: float,
    ) -> list[GeneralObsType]:
        """
        扩展观测空间（W/O Phase 版本）

        在原始观测后只添加：
        - 当前电压（归一化到 [-1, 1]）
        - 电压导数（归一化）
        - outage one-hot（6 维）

        不包含 phase indicator。

        归一化范围：
        - voltage: [0.95, 1.05] pu -> [-1, 1]（使用 1.0 pu 作为中点）
        - dv: [-0.01, 0.01] pu/step -> [-1, 1]（使用 0.01 pu/step 作为最大值）
        """
        # 归一化电压：(V - 1.0) / 0.05 将 [0.95, 1.05] 映射到 [-1, 1]
        v_normalized = np.clip((voltage - 1.0) / 0.05, -1.0, 1.0)

        # 归一化导数：dv / 0.01 将 [-0.01, 0.01] 映射到 [-1, 1]
        dv_normalized = np.clip(dv / 0.01, -1.0, 1.0)

        # 创建扩展向量（只包含 voltage 和 dv，不包含 phase）
        extension = np.array(
            [v_normalized, dv_normalized],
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
        """获取单个智能体的观测空间（W/O Phase 版本）"""
        # 直接调用 MapdnEnvInterface 获取基础观测空间，跳过所有父类的扩展逻辑
        base_space = super(
            MapdnTransientInterface, self
        ).get_single_observation_space(agent)

        if not self._extended_obs_enabled:
            return base_space

        # 扩展观测空间：原始维度 + 2 (voltage, dv) + 6 (outage one-hot) = +8
        extended_low = np.concatenate(
            [
                base_space.low.flatten(),
                np.array([-1.0, -1.0], dtype=np.float32),  # voltage, dv
                np.array([0.0] * 6, dtype=np.float32),  # outage one-hot 范围 [0, 1]
            ]
        )
        extended_high = np.concatenate(
            [
                base_space.high.flatten(),
                np.array([1.0, 1.0], dtype=np.float32),  # voltage, dv
                np.array([1.0] * 6, dtype=np.float32),
            ]
        )

        return gym.spaces.Box(
            low=extended_low,
            high=extended_high,
            dtype=np.float32,
        )


__all__ = ["MapdnWoPhaseInterface"]
