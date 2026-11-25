"""
MuJoCo 环境工厂
"""

from typing import Any

from harl.utils.env_factories.base import BaseEnvFactory


class MamujocoEnvFactory(BaseEnvFactory):
    """MuJoCo 环境工厂"""

    env_name = "mamujoco"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.mamujoco.multiagent_mujoco.mujoco_multi import MujocoMulti

        return MujocoMulti(env_args=env_args)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.mamujoco.multiagent_mujoco.mujoco_multi import MujocoMulti

        return MujocoMulti(env_args=env_args)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.mamujoco.multiagent_mujoco.mujoco_multi import MujocoMulti

        env = MujocoMulti(env_args=env_args)
        return env, True, True, True, 1

