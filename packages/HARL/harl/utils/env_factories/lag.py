"""
LAG 环境工厂
"""

from typing import Any

from harl.utils.env_factories.base import BaseEnvFactory


class LagEnvFactory(BaseEnvFactory):
    """LAG 环境工厂"""

    env_name = "lag"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.lag.lag_env import LAGEnv

        return LAGEnv(env_args)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.lag.lag_env import LAGEnv

        return LAGEnv(env_args)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.lag.lag_env import LAGEnv

        env = LAGEnv(env_args)
        return env, True, True, True, 1

