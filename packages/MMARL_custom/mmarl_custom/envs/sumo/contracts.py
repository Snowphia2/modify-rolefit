"""SUMO评估所需的最小环境接口，不暴露学习器。"""

from typing import Any, Protocol
import numpy as np
from sumo_rl import SumoEnvironment
from mmarl.framework.envs.sumo.mmarl.config import SumoEnvConfig


class TrafficEnvironment(Protocol):
    agents: list[str]
    n_agents: int
    observation_space: list[Any]
    action_space: list[Any]
    root_env: SumoEnvironment
    config: SumoEnvConfig

    def seed(self, seed: int) -> None: ...
    def reset(self) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]: ...
    def step(self, actions: list[np.ndarray]) -> tuple: ...
    def queues(self) -> np.ndarray: ...
    def close(self) -> None: ...
