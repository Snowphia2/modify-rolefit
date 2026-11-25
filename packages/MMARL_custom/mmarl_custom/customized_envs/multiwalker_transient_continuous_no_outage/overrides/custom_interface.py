"""
无 Outage 连续暂态环境自定义 Interface

注入自定义的 NoOutageMultiWalkerEnv（无 Outage Observation）。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .no_outage_env import NoOutageMultiWalkerEnv


@override_candidate(MultiWalkerEnvInterface)
class NoOutageContinuousEnvInterface(MultiWalkerEnvInterface):
    """
    无 Outage 连续暂态环境 Interface

    注入自定义的 NoOutageMultiWalkerEnv（无 Outage Observation）。
    """

    def _create_environments(self, cfg):
        """覆写：注入自定义 env 类"""
        args = cfg.to_harl_env_args()

        # 注入自定义 env 类
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = NoOutageMultiWalkerEnv

        return self._create_environments_with_args(args)


__all__ = ["NoOutageContinuousEnvInterface"]
