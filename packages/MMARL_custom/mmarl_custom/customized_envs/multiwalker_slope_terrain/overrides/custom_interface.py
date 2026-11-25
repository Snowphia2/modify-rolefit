"""
斜坡地形环境自定义 Interface

注入斜坡环境专用的 NoOutageMultiWalkerEnv（无 Outage Observation）。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .slope_env import NoOutageMultiWalkerEnv

# 复用现有的 NoOutageContinuousEnvInterface
from mmarl_custom.customized_envs.multiwalker_transient_continuous_no_outage.overrides.custom_interface import (
    NoOutageContinuousEnvInterface,
)


@override_candidate(MultiWalkerEnvInterface)
class SlopeTerrainEnvInterface(NoOutageContinuousEnvInterface):
    """
    斜坡地形环境 Interface

    注入斜坡环境专用的 NoOutageMultiWalkerEnv（无 Outage Observation）。
    """

    def _create_environments(self, cfg):
        """覆写：注入自定义 env 类"""
        args = cfg.to_harl_env_args()

        # 注入自定义 env 类
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = NoOutageMultiWalkerEnv

        return self._create_environments_with_args(args)


__all__ = ["SlopeTerrainEnvInterface"]
