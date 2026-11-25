"""现有训练接口的数组适配层；积分、动作映射、观测和奖励均在 C++。"""

from __future__ import annotations

from types import SimpleNamespace

import envpool
import numpy as np

REASONS = {
    1: "nonfinite",
    2: "pole_slip",
    3: "frequency_limit",
    4: "sustained_oscillation_or_low_voltage",
    5: "time_limit",
    6: "survived",
    7: "success",
    8: "timeout_unsettled",
    9: "solver_error",
}


class NativeVectorEnv:
    def __init__(self, task_id: str, num_envs: int, num_threads: int = 3, **config):
        self.pool = envpool.make_gymnasium(
            task_id, num_envs=num_envs, num_threads=num_threads, **config
        )
        self.n = self.n_envs = num_envs
        self.ng = self.n_agents = self.pool.observation_space.shape[0]
        self.obs_dim = self.pool.observation_space.shape[1]
        self.task_id = task_id
        self._obs = None
        self._critic = None
        self.state = {}
        self.plant = SimpleNamespace(
            n_envs=num_envs, ng=self.ng, dt=self.pool.config["dt"], h=self.pool.config["h"]
        )
        self.reset()
        self.state_dim = self._critic.shape[-1]

    def _store(self, obs, info):
        ids = np.asarray(info["env_id"], int)
        if self._obs is None:
            self._obs = np.empty((self.n, *obs.shape[1:]), obs.dtype)
            self._critic = np.empty((self.n, info["critic"].shape[-1]), info["critic"].dtype)
        self._obs[ids] = obs
        self._critic[ids] = info["critic"]
        for key in [
            "duration",
            "fraction",
            "delta_omega",
            "frequency",
            "theta",
            "power",
            "voltage",
            "source_voltage",
            "time",
            "x",
            "actual_open",
            "first_slip",
            "max_slip",
            "mask",
            "command",
            "M",
            "D",
        ]:
            if key not in self.state:
                self.state[key] = np.empty((self.n, *info[key].shape[1:]), info[key].dtype)
            self.state[key][ids] = info[key]
        for key in [
            "x",
            "theta",
            "delta_omega",
            "duration",
            "actual_open",
            "first_slip",
            "max_slip",
            "mask",
            "time",
        ]:
            setattr(self.plant, key, self.state[key])
        self.command = self.state["command"]
        self.M = self.state["M"]
        self.D = self.state["D"]

    def reset(self, indices=None, durations=None, fractions=None):
        ids = (
            np.arange(self.n, dtype=np.int32) if indices is None else np.asarray(indices, np.int32)
        )
        if durations is not None or fractions is not None:
            duration_values = (
                [] if durations is None else np.broadcast_to(durations, (len(ids),)).tolist()
            )
            fraction_values = (
                [] if fractions is None else np.broadcast_to(fractions, (len(ids),)).tolist()
            )
            self.pool._set_scenarios(ids.tolist(), duration_values, fraction_values)
        obs, info = self.pool.reset(ids)
        if info["solver_error"].any():
            raise RuntimeError("C++ 后端重置失败")
        self._store(obs, info)
        return self._obs.copy(), self._critic.copy()

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.pool.step(actions)
        if info["solver_error"].any():
            raise RuntimeError("C++ 求解器失败，状态标记已保存在原生结果中")
        self._store(obs, info)
        episodes = []
        for i in np.flatnonzero(terminated | truncated):
            if info["invalid_transition"][i]:
                continue
            reason = REASONS[int(info["reason"][i])]
            episodes.append(
                dict(
                    slot=int(i),
                    reason=reason,
                    success=bool(info["success"][i]),
                    duration_s=float(info["duration"][i]),
                    end_s=float(info["time"][i]),
                    steps=int(info["count"][i]),
                    episode_return=float(info["episode_return"][i]),
                    actual_open_s=info["actual_open"][i].tolist(),
                    slip_s=float(info["first_slip"][i]) if info["first_slip"][i] >= 0 else None,
                )
            )
        for episode in episodes:
            i = episode["slot"]
            if "Load" in self.task_id or "FMU" in self.task_id:
                episode.update(
                    fraction=float(info["fraction"][i]),
                    return_=float(info["episode_return"][i]),
                    raw_return=float(info["raw_return"][i]),
                    max_spread_hz=float(info["max_spread_hz"][i]),
                    min_voltage_ratio=float(info["episode_min_voltage_ratio"][i]),
                )
            else:
                episode["metrics"] = (
                    dict(
                        zip(["sync_hz", "oscillation_hz", "angle_deg"], info["metrics"][i].tolist())
                    )
                    if info["count"][i]
                    >= round(self.pool.config["horizon_s"] / self.pool.config["dt"])
                    and not self.pool.config["survival_only"]
                    else None
                )
        info = dict(info, episodes=episodes)
        return self._obs.copy(), self._critic.copy(), reward, terminated, truncated, info

    def close(self):
        self.pool.close()
