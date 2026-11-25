"""
MAPDN Curriculum W/O Phase 实验

消融实验：去掉 phase indicator 和 phase reward
- 保留：voltage 和 dv 观测 + outage one-hot
- 去掉：phase indicator（观测中的 phase 维度）和 phase reward
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import MapdnCurriculumWoPhaseConfig


class MapdnCurriculumWoPhaseEnv(BaseCustomizedEnv):
    """MAPDN Curriculum W/O Phase 定制环境"""

    default_config_cls = MapdnCurriculumWoPhaseConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
