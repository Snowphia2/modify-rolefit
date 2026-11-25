"""OpenModelica 原生环境。"""

import numpy as np
from envpool.python.api import py_env

from .openmodelica_envpool import _VSGEnvPool, _VSGEnvSpec

VSGEnvSpec, VSGDMEnvPool, _Gym = py_env(_VSGEnvSpec, _VSGEnvPool)


class VSGGymnasiumEnvPool(_Gym):
    """保留原任务终止语义；动作校验属于接口层。"""

    metadata = dict(_Gym.metadata, render_modes=[])

    def send(self, action, env_id=None):
        action = np.asarray(action, dtype=np.float64)
        count = self.config["num_envs"] if env_id is None else len(env_id)
        expected = (count, *self.action_space.shape)
        if action.shape != expected:
            raise ValueError(f"动作维度应为 {expected}，实际为 {action.shape}")
        if not np.isfinite(action).all():
            raise ValueError("动作含非有限数值")
        return super().send(action, env_id)

    def step(self, action, env_id=None):
        obs, reward, _, _, info = super().step(action, env_id)
        return obs, reward, info["terminated"], info["truncated"], info

    def recv(self, reset=False, return_info=True):
        value = super().recv(reset=reset, return_info=return_info)
        if reset:
            return value
        obs, reward, _, _, info = value
        return obs, reward, info["terminated"], info["truncated"], info
