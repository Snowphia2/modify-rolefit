"""
gamma999 标准训练实验

使用 custom 环境、全程 terrain 地形、gamma=0.999 的标准训练配置。
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import Gamma999Config


class Gamma999Env(BaseCustomizedEnv):
    """gamma999 定制环境"""

    # 类属性：直接指定配置类
    default_config_cls = Gamma999Config

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
