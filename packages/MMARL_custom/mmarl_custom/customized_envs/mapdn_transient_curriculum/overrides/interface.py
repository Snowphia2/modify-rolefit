"""
MAPDN Transient Curriculum Interface

继承 MapdnTransientInterface，添加 outage_status 支持。
在观测空间中追加 outage one-hot（6 维）。
"""

from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl_custom.customized_envs.mapdn_transient.overrides.interface import (
    MapdnTransientInterface,
)
from mmarl.framework.core.env import (
    ActionAvailableType,
    GeneralObsType,
    GeneralShareObservationType,
)

if TYPE_CHECKING:
    from mmarl_custom.customized_envs.mapdn_transient_curriculum.exp_config import (
        MapdnTransientCurriculumEnvConfig,
    )


from mmarl.framework.envs.mapdn.harl.mapdn_interface import MapdnEnvInterface


@override_candidate(MapdnEnvInterface)
class MapdnTransientCurriculumInterface(MapdnTransientInterface):
    """
    MAPDN 暂态课程学习接口

    在 MapdnTransientInterface 基础上：
    1. 添加 outage_status（6 维布尔数组）
    2. 在扩展观测中追加 outage one-hot（6 维）
    3. 提供方法供 Playbook 更新 outage_status
    4. 提供方法供 Playbook 动态调整单个 sgen 的可用无功上限
    """

    _outage_status: np.ndarray
    _base_s_max: np.ndarray
    _q_limit_reduction: np.ndarray

    def __init__(self, cfg: "MapdnTransientCurriculumEnvConfig"):
        """
        初始化 MAPDN 暂态课程学习接口

        :param cfg: 环境配置对象
        """
        self._outage_status = np.zeros(6, dtype=bool)
        self._base_s_max = np.zeros(0, dtype=np.float64)
        self._q_limit_reduction = np.zeros(0, dtype=np.float64)

        super().__init__(cfg)  # type: ignore[reportArgumentType]

        if hasattr(self.root_env, "s_max"):
            s_max = np.asarray(self.root_env.s_max, dtype=np.float64)
            self._base_s_max = s_max.copy()
            self._q_limit_reduction = np.zeros_like(self._base_s_max)

    def reset(
        self,
    ) -> tuple[
        list[GeneralObsType],
        list[GeneralShareObservationType],
        list[ActionAvailableType] | None,
    ]:
        """
        重置环境（清空 outage_status，并恢复所有 q limit derate）
        """
        self._outage_status.fill(False)
        self.clear_all_q_limit_derates()

        obs, share_obs, avail_actions = super().reset()

        if hasattr(self.root_env, "s_max"):
            s_max = np.asarray(self.root_env.s_max, dtype=np.float64)
            if self._base_s_max.size == 0 or s_max.shape != self._base_s_max.shape:
                self._base_s_max = s_max.copy()
                self._q_limit_reduction = np.zeros_like(self._base_s_max)
            else:
                self.root_env.s_max = self._base_s_max.copy()
                self._q_limit_reduction.fill(0.0)

        return obs, share_obs, avail_actions

    def _extend_observations(
        self,
        obs: list[GeneralObsType],
        voltage: float,
        dv: float,
    ) -> list[GeneralObsType]:
        """
        扩展观测空间

        在父类扩展（voltage, dv, phase）基础上，追加：
        - outage_status：6 维 one-hot（布尔转浮点）
        """
        obs = super()._extend_observations(obs, voltage, dv)

        outage_one_hot = self._outage_status.astype(np.float32)

        extended_obs = []
        for o in obs:
            o_array = np.asarray(o, dtype=np.float32).flatten()
            extended = np.concatenate([o_array, outage_one_hot])
            extended_obs.append(extended)

        return extended_obs

    def get_single_observation_space(self, agent: str) -> gym.spaces.Box:
        """获取单个智能体的观测空间"""
        base_space = super().get_single_observation_space(agent)

        if not self._extended_obs_enabled:
            return base_space

        extended_low = np.concatenate(
            [
                base_space.low.flatten(),
                np.array([0.0] * 6, dtype=np.float32),
            ]
        )
        extended_high = np.concatenate(
            [
                base_space.high.flatten(),
                np.array([1.0] * 6, dtype=np.float32),
            ]
        )

        return gym.spaces.Box(
            low=extended_low,
            high=extended_high,
            dtype=np.float32,
        )

    def set_outage_status(self, agent_idx: int, status: bool) -> None:
        """
        设置指定 agent 的 outage 状态

        :param agent_idx: Agent 索引（0-5）
        :param status: Outage 状态（True=outage，False=正常）
        """
        if 0 <= agent_idx < len(self._outage_status):
            self._outage_status[agent_idx] = status

    def get_outage_status(self, agent_idx: int) -> bool:
        """
        获取指定 agent 的 outage 状态

        :param agent_idx: Agent 索引（0-5）
        :return: Outage 状态
        """
        if 0 <= agent_idx < len(self._outage_status):
            return bool(self._outage_status[agent_idx])
        return False

    def clear_all_outage(self) -> None:
        """清除所有 agent 的 outage 状态"""
        self._outage_status.fill(False)

    def apply_q_limit_derate(self, agent_idx: int, reduction: float) -> None:
        """
        动态降低指定 sgen 的可用视在功率上限。

        reduction 语义与 outage_reduction 保持一致：0.8 表示削减 80%，保留 20% 容量。
        为避免 sqrt(s_max^2 - p^2) 数值非法，会保证新上限至少略高于当前有功功率。
        """
        if not hasattr(self.root_env, "s_max"):
            return
        if not (0 <= agent_idx < len(self._base_s_max)):
            return

        reduction = float(np.clip(reduction, 0.0, 0.99))
        current_p = 0.0
        powergrid = getattr(self.root_env, "powergrid", None)
        if powergrid is not None and hasattr(powergrid, "sgen"):
            current_p = float(abs(powergrid.sgen["p_mw"].iloc[agent_idx]))

        base_limit = float(self._base_s_max[agent_idx])
        target_limit = base_limit * (1.0 - reduction)
        safe_limit = max(current_p + 1e-6, target_limit)

        s_max = np.asarray(self.root_env.s_max, dtype=np.float64).copy()
        s_max[agent_idx] = safe_limit
        self.root_env.s_max = s_max
        self._q_limit_reduction[agent_idx] = reduction

    def restore_q_limit_derate(self, agent_idx: int) -> None:
        """恢复指定 sgen 的基础视在功率上限。"""
        if not hasattr(self.root_env, "s_max"):
            return
        if not (0 <= agent_idx < len(self._base_s_max)):
            return

        s_max = np.asarray(self.root_env.s_max, dtype=np.float64).copy()
        s_max[agent_idx] = self._base_s_max[agent_idx]
        self.root_env.s_max = s_max
        self._q_limit_reduction[agent_idx] = 0.0

    def clear_all_q_limit_derates(self) -> None:
        """恢复所有 sgen 的基础视在功率上限。"""
        if not hasattr(self.root_env, "s_max"):
            return
        if self._base_s_max.size == 0:
            return
        self.root_env.s_max = self._base_s_max.copy()
        self._q_limit_reduction.fill(0.0)
