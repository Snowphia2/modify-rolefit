"""
MAPDN 暂态/稳态自适应实验

将暂态/稳态自适应框架应用于 MAPDN 电压控制环境，
实现基于电压导数的动态阶段判定和奖励调整。
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import MapdnTransientConfig


class MapdnTransientEnv(BaseCustomizedEnv):
    """MAPDN 暂态/稳态自适应定制环境"""

    default_config_cls = MapdnTransientConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
