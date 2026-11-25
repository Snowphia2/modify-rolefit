"""
Overcooked Baseline 实验

使用 Overcooked 环境的基准训练配置。
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import OvercookedBaselineConfig


class OvercookedBaselineEnv(BaseCustomizedEnv):
    """Overcooked Baseline 定制环境"""
    
    # 类属性：直接指定配置类
    default_config_cls = OvercookedBaselineConfig
    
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
    "OvercookedBaselineEnv",
    "OvercookedBaselineConfig",
]

