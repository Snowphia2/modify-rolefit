"""
PettingZoo 环境工厂
"""

from typing import Any

from harl.utils.env_factories.base import BaseEnvFactory


class PettingZooMPEEnvFactory(BaseEnvFactory):
    """PettingZoo MPE 环境工厂"""

    env_name = "pettingzoo_mpe"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.pettingzoo_mpe.pettingzoo_mpe_env import PettingZooMPEEnv

        assert env_args["scenario"] in [
            "simple_v2",
            "simple_spread_v2",
            "simple_reference_v2",
            "simple_speaker_listener_v3",
        ], "only cooperative scenarios in MPE are supported"
        return PettingZooMPEEnv(env_args)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.pettingzoo_mpe.pettingzoo_mpe_env import PettingZooMPEEnv

        return PettingZooMPEEnv(env_args)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.pettingzoo_mpe.pettingzoo_mpe_env import PettingZooMPEEnv

        env = PettingZooMPEEnv({**env_args, "render_mode": "human"})
        return env, True, True, True, 1


class PettingZooMWEnvFactory(BaseEnvFactory):
    """PettingZoo MultiWalker 环境工厂（HARL 原始环境）"""

    env_name = "pettingzoo_mw"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.pettingzoo_mw.pettingzoo_mw_env import PettingZooMWEnv

        return PettingZooMWEnv(env_args)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.pettingzoo_mw.pettingzoo_mw_env import PettingZooMWEnv

        env_args["custom"]["is_eval"] = True
        return PettingZooMWEnv(env_args)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.pettingzoo_mw.pettingzoo_mw_env import PettingZooMWEnv

        env = PettingZooMWEnv({**env_args, "render_mode": "rgb_array"})
        return env, True, True, False, 1


class PettingZooMWLLMEnvFactory(BaseEnvFactory):
    """PettingZoo MultiWalker LLM 环境工厂"""

    env_name = "pettingzoo_mw_llm"

    def _create_train_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.pettingzoo_mw_llm.pettingzoo_mw_llm_env import (
            PettingZooMWLLMEnv,
        )

        return PettingZooMWLLMEnv(env_args)

    def _create_eval_instance(self, env_args: dict[str, Any]) -> Any:
        from harl.envs.pettingzoo_mw_llm.pettingzoo_mw_llm_env import (
            PettingZooMWLLMEnv,
        )

        env_args["custom"]["is_eval"] = True
        return PettingZooMWLLMEnv(env_args)

    def _create_render_instance(
        self, env_args: dict[str, Any]
    ) -> tuple[Any, bool, bool, bool, int]:
        from harl.envs.pettingzoo_mw_llm.pettingzoo_mw_llm_env import (
            PettingZooMWLLMEnv,
        )

        env = PettingZooMWLLMEnv({**env_args, "render_mode": "rgb_array"})
        return env, True, True, False, 1

