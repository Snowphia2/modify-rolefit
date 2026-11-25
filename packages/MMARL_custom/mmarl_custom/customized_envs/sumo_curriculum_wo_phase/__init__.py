"""
SUMO Curriculum W/O Phase 实验

消融实验：去掉 phase indicator 和 phase reward
- 保留：t_max 和 dt_max 观测
- 去掉：phase indicator（观测中的 phase 维度）和 phase reward
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import SumoCurriculumWoPhaseConfig


class SumoCurriculumWoPhaseEnv(BaseCustomizedEnv):
    """SUMO Curriculum W/O Phase 定制环境"""

    default_config_cls = SumoCurriculumWoPhaseConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
