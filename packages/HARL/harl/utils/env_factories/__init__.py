"""
环境工厂模块

导出所有环境工厂类和注册表
"""

from harl.utils.env_factories.base import BaseEnvFactory
from harl.utils.env_factories.smac import SmacEnvFactory, SmacV2EnvFactory
from harl.utils.env_factories.mujoco import MamujocoEnvFactory
from harl.utils.env_factories.pettingzoo import (
    PettingZooMPEEnvFactory,
    PettingZooMWEnvFactory,
    PettingZooMWLLMEnvFactory,
)
from harl.utils.env_factories.gym import GymEnvFactory
from harl.utils.env_factories.football import FootballEnvFactory
from harl.utils.env_factories.lag import LagEnvFactory
from harl.utils.env_factories.sumo import SumoEnvFactory, SumoLLMEnvFactory
from harl.utils.env_factories.mapdn import MapdnEnvFactory, MapdnLLMEnvFactory
from harl.utils.env_factories.dexhands import DexHandsEnvFactory

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 工厂注册表
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ENV_FACTORY_REGISTRY: dict[str, BaseEnvFactory] = {
    "smac": SmacEnvFactory(),
    "smacv2": SmacV2EnvFactory(),
    "mamujoco": MamujocoEnvFactory(),
    "pettingzoo_mpe": PettingZooMPEEnvFactory(),
    "pettingzoo_mw": PettingZooMWEnvFactory(),
    "gym": GymEnvFactory(),
    "football": FootballEnvFactory(),
    "lag": LagEnvFactory(),
    "sumo": SumoEnvFactory(),
    "sumo_llm": SumoLLMEnvFactory(),
    "mapdn": MapdnEnvFactory(),
    "mapdn_llm": MapdnLLMEnvFactory(),
    "pettingzoo_mw_llm": PettingZooMWLLMEnvFactory(),
    "dexhands": DexHandsEnvFactory(),
}

__all__ = [
    "BaseEnvFactory",
    "SmacEnvFactory",
    "SmacV2EnvFactory",
    "MamujocoEnvFactory",
    "PettingZooMPEEnvFactory",
    "PettingZooMWEnvFactory",
    "PettingZooMWLLMEnvFactory",
    "GymEnvFactory",
    "FootballEnvFactory",
    "LagEnvFactory",
    "SumoEnvFactory",
    "SumoLLMEnvFactory",
    "MapdnEnvFactory",
    "MapdnLLMEnvFactory",
    "DexHandsEnvFactory",
    "ENV_FACTORY_REGISTRY",
]
