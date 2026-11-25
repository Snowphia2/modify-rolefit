"""
连续暂态环境自定义 Interface

注入自定义的 MultiWalkerEnv（带 RewardMode 支持）。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .mw_continuous_env import MultiWalkerEnv


@override_candidate(MultiWalkerEnvInterface)
class ContinuousEnvInterface(MultiWalkerEnvInterface):
    """
    连续暂态环境 Interface

    注入自定义的 MultiWalkerEnv（带 RewardMode 支持）。
    """

    def _create_environments(self, cfg):
        """覆写：注入自定义 env 类"""
        args = cfg.to_harl_env_args()

        # 注入自定义 env 类
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = MultiWalkerEnv

        return self._create_environments_with_args(args)


__all__ = ["ContinuousEnvInterface"]

