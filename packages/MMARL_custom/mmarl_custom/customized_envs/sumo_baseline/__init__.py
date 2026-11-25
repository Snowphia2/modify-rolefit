"""
SUMO baseline 标准训练实验

使用 SUMO 环境的标准训练配置。
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import SumoBaselineConfig


class SumoBaselineEnv(BaseCustomizedEnv):
    """SUMO baseline 定制环境"""

    # 类属性：直接指定配置类
    default_config_cls = SumoBaselineConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )

