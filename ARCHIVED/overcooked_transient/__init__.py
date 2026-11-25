"""
Overcooked Transient 实验

支持订单激增事件和课程学习的 Overcooked 环境。
"""

from mmarl.framework.core.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import OvercookedTransientConfig


class OvercookedTransientEnv(BaseCustomizedEnv):
    """Overcooked Transient 定制环境"""
    
    default_config_cls = OvercookedTransientConfig
    
    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint
        
        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )


# 导出配置类，供运行配置使用
__all__ = [
    "OvercookedTransientEnv",
    "OvercookedTransientConfig",
]
