"""
SUMO Curriculum W/O Disturb 实验

消融实验：去掉 disturb observation（t_max 和 dt_max）
- 保留：phase indicator 和 phase reward
- 去掉：disturb observation（t_max 和 dt_max）
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import SumoCurriculumWoDisturbConfig


class SumoCurriculumWoDisturbEnv(BaseCustomizedEnv):
    """SUMO Curriculum W/O Disturb 定制环境"""

    default_config_cls = SumoCurriculumWoDisturbConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
