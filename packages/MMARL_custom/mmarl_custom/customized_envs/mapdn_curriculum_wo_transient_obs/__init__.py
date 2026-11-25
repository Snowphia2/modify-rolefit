"""
MAPDN Curriculum W/O Transient Obs 实验

消融实验：去掉暂态观测（voltage 和 dv）
- 保留：phase indicator 和 phase reward + outage one-hot
- 去掉：voltage 和 dv 观测
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import MapdnCurriculumWoTransientObsConfig


class MapdnCurriculumWoTransientObsEnv(BaseCustomizedEnv):
    """MAPDN Curriculum W/O Transient Obs 定制环境"""

    default_config_cls = MapdnCurriculumWoTransientObsConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
