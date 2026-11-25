"""
Overcooked 环境模块

提供 Overcooked AI 环境的 PettingZoo 包装器和配置类。
"""

from .overcooked_env_config import OvercookedEnvConfig
from .pettingzoo_overcooked_env import PettingZooOvercookedEnv

__all__ = [
    "OvercookedEnvConfig",
    "PettingZooOvercookedEnv",
]




