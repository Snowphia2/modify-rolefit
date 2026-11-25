"""
SUMO 课程学习实验

实现 30M 步的课程学习策略：
- 阶段 1 (0-10M)：无扰动 - 稳态学习
- 阶段 2 (10M-15M)：Small Surge - 每次注入 20-40 辆车
- 阶段 3 (15M-20M)：Large Surge - 每次注入 60-100 辆车
- 阶段 4-7 (20M-30M)：LaneClose 轮换（4 条 lane）
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import SumoCurriculumConfig


class SumoCurriculumEnv(BaseCustomizedEnv):
    """SUMO 课程学习定制环境"""

    default_config_cls = SumoCurriculumConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
