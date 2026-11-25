"""
SMAC 环境工厂
"""

from typing import Any

from harl.utils.env_factories.base import BaseEnvFactory


class SmacEnvFactory(BaseEnvFactory):
    """SMAC 环境工厂"""

    env_name = "smac"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.smac.StarCraft2_Env import StarCraft2Env

        return StarCraft2Env(env_args)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.smac.StarCraft2_Env import StarCraft2Env

        return StarCraft2Env(env_args)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.smac.StarCraft2_Env import StarCraft2Env

        env = StarCraft2Env(args=env_args)
        # smac does not support manually calling the render() function
        # instead, it use save_replay()
        return env, False, True, False, 1


class SmacV2EnvFactory(BaseEnvFactory):
    """SMACv2 环境工厂"""

    env_name = "smacv2"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.smacv2.smacv2_env import SMACv2Env

        return SMACv2Env(env_args)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.smacv2.smacv2_env import SMACv2Env

        return SMACv2Env(env_args)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.smacv2.smacv2_env import SMACv2Env

        env = SMACv2Env(args=env_args)
        return env, False, True, False, 1

