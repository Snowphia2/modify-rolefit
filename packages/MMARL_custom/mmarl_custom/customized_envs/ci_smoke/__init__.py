"""CI 冒烟 CustomizedEnv"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import CiSmokeConfig


class CiSmokeEnv(BaseCustomizedEnv):
    """CI 冒烟环境"""

    default_config_cls = CiSmokeConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import (
            CiSmokeTrainEntrypoint,
            CiSmokeEvalEntrypoint,
            CiSmokeRenderEntrypoint,
        )

        return EntrypointBundle(
            train=CiSmokeTrainEntrypoint,
            eval=CiSmokeEvalEntrypoint,
            render=CiSmokeRenderEntrypoint,
        )
