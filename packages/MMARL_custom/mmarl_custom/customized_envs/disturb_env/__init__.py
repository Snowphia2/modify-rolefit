"""
disturb_env 标准训练实验

使用自定义环境（增加摩擦力和包裹质量 observation）、渐进式随机扰动训练、
参数网格评估的完整实验配置。
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import DisturbEnvConfig


class DisturbEnv(BaseCustomizedEnv):
    """disturb_env 定制环境"""

    # 类属性：直接指定配置类
    default_config_cls = DisturbEnvConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )

