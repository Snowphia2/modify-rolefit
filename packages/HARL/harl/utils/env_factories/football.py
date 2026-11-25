"""
Football 环境工厂
"""

from typing import Any

from harl.utils.env_factories.base import BaseEnvFactory


class FootballEnvFactory(BaseEnvFactory):
    """Football 环境工厂"""

    env_name = "football"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.football.football_env import FootballEnv

        return FootballEnv(env_args)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.football.football_env import FootballEnv

        return FootballEnv(env_args)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.football.football_env import FootballEnv

        env = FootballEnv(env_args)
        # football renders automatically
        return env, False, True, True, 1

