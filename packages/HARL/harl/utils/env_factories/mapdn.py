"""
MapDN 环境工厂
"""

from typing import Any
from dacite import from_dict

from harl.utils.env_factories.base import BaseEnvFactory


class MapdnEnvFactory(BaseEnvFactory):
    """MapDN 环境工厂"""

    env_name = "mapdn"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.mapdn.mapdn_env import MapdnHARLEnv, MapdnEnvConfig

        env_args1 = from_dict(MapdnEnvConfig, env_args)
        return MapdnHARLEnv(env_args1)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.mapdn.mapdn_env import MapdnHARLEnv, MapdnEnvConfig

        env_args1 = from_dict(MapdnEnvConfig, env_args)
        return MapdnHARLEnv(env_args1, is_eval=True)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.mapdn.mapdn_env import MapdnHARLEnv, MapdnEnvConfig

        env_args1 = from_dict(MapdnEnvConfig, env_args)
        env = MapdnHARLEnv(env_args1)
        return env, True, True, True, 1


class MapdnLLMEnvFactory(BaseEnvFactory):
    """MapDN LLM 环境工厂"""

    env_name = "mapdn_llm"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.mapdn.mapdn_env import MapdnEnvConfig
        from harl.envs.mapdn_llm.mapdn_llm_env import MapdnLLMEnv

        env_args1 = from_dict(MapdnEnvConfig, env_args)
        return MapdnLLMEnv(env_args1)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.mapdn.mapdn_env import MapdnEnvConfig
        from harl.envs.mapdn_llm.mapdn_llm_env import MapdnLLMEnv

        env_args1 = from_dict(MapdnEnvConfig, env_args)
        return MapdnLLMEnv(env_args1, is_eval=True)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.mapdn.mapdn_env import MapdnEnvConfig
        from harl.envs.mapdn_llm.mapdn_llm_env import MapdnLLMEnv

        env_args1 = from_dict(MapdnEnvConfig, env_args)
        env = MapdnLLMEnv(env_args1)
        return env, True, True, True, 1

