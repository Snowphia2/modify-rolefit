"""
SUMO 暂态/稳态自适应实验

将暂态/稳态自适应框架应用于 SUMO 交通控制环境，
实现基于路网最大等待时间的动态阶段判定和奖励调整。
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import SumoTransientConfig


class SumoTransientEnv(BaseCustomizedEnv):
    """SUMO 暂态/稳态自适应定制环境"""

    default_config_cls = SumoTransientConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
