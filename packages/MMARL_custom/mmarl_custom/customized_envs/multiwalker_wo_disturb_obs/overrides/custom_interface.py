"""
W/O Disturb Obs 环境自定义 Interface

注入自定义的 MultiWalkerEnv（精简观测版本）。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .mw_wo_disturb_env import MultiWalkerEnv


@override_candidate(MultiWalkerEnvInterface)
class WoDisturbObsEnvInterface(MultiWalkerEnvInterface):
    """
    W/O Disturb Obs 环境 Interface

    注入自定义的 MultiWalkerEnv（精简观测版本，去掉 weight 和 one-hot）。
    """

    def _create_environments(self, cfg):
        """覆写：注入自定义 env 类"""
        args = cfg.to_harl_env_args()

        # 注入自定义 env 类
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = MultiWalkerEnv

        return self._create_environments_with_args(args)


__all__ = ["WoDisturbObsEnvInterface"]
