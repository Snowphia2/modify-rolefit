"""
DexHands 环境工厂

特殊处理：DexHands 不支持多线程，需要特殊处理
"""

from typing import Any

from harl.utils.env_factories.base import BaseEnvFactory


class DexHandsEnvFactory(BaseEnvFactory):
    """DexHands 环境工厂"""

    env_name = "dexhands"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        # DexHands 不支持多线程，在 make_train_env 中特殊处理
        raise NotImplementedError("DexHands does not support running multiple instances")

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        # DexHands 不支持多线程
        raise NotImplementedError("DexHands does not support running multiple instances")

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.dexhands.dexhands_env import DexHandsEnv

        env = DexHandsEnv({"n_threads": 64, **env_args})
        # dexhands renders automatically
        # dexhands uses parallel envs, thus dimension is already expanded
        return env, False, False, False, 64

