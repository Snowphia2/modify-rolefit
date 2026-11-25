"""
MAPDN 暂态课程学习实验

将暂态/稳态自适应框架应用于 MAPDN 电压控制环境，
实现基于电压导数的动态阶段判定和奖励调整。
支持 Agent Outage 课程学习。
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import MapdnTransientCurriculumConfig


class MapdnTransientCurriculumEnv(BaseCustomizedEnv):
    """MAPDN 暂态课程学习定制环境"""

    default_config_cls = MapdnTransientCurriculumConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
