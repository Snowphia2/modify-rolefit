"""
SUMO 环境工厂
"""

from typing import Any
from dacite import from_dict

from harl.utils.env_factories.base import BaseEnvFactory


class SumoEnvFactory(BaseEnvFactory):
    """SUMO 环境工厂"""

    env_name = "sumo"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.sumo.pettingzoo_sumo_env import (
            PettingZooSumoEnv,
            SumoEnvConfig,
        )

        env_args1 = from_dict(SumoEnvConfig, env_args)
        return PettingZooSumoEnv(env_args1)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.sumo.pettingzoo_sumo_env import (
            PettingZooSumoEnv,
            SumoEnvConfig,
        )

        env_args1 = from_dict(SumoEnvConfig, env_args)
        begin_time = 1700
        env_args1.begin_time = begin_time
        return PettingZooSumoEnv(env_args1)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.sumo.pettingzoo_sumo_env import (
            PettingZooSumoEnv,
            SumoEnvConfig,
        )

        env_args1 = from_dict(SumoEnvConfig, env_args)
        env_args1.render_mode = "rgb_array"
        env = PettingZooSumoEnv(env_args1)
        return env, True, True, True, 1


class SumoLLMEnvFactory(BaseEnvFactory):
    """SUMO LLM 环境工厂"""

    env_name = "sumo_llm"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.sumo_llm.pettingzoo_sumo_llm_env import PettingZooSumoLLMEnv
        from harl.envs.sumo.pettingzoo_sumo_env import SumoEnvConfig

        env_args1 = from_dict(SumoEnvConfig, env_args)
        return PettingZooSumoLLMEnv(env_args1)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.sumo_llm.pettingzoo_sumo_llm_env import PettingZooSumoLLMEnv
        from harl.envs.sumo.pettingzoo_sumo_env import SumoEnvConfig

        env_args1 = from_dict(SumoEnvConfig, env_args)
        begin_time = 1700
        env_args1.begin_time = begin_time
        return PettingZooSumoLLMEnv(env_args1)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.sumo_llm.pettingzoo_sumo_llm_env import PettingZooSumoLLMEnv
        from harl.envs.sumo.pettingzoo_sumo_env import SumoEnvConfig

        env_args1 = from_dict(SumoEnvConfig, env_args)
        env_args1.render_mode = "rgb_array"
        env = PettingZooSumoLLMEnv(env_args1)
        return env, True, True, True, 1

