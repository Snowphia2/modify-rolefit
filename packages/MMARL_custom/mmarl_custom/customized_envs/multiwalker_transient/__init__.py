"""
MultiWalker 暂态环境

基于稳态-暂态自适应强化学习框架的 MultiWalker 定制环境。
包含扰动感知观测、暂态判定和事件系统。
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import TransientEnvConfig, TransientEnvRunConfig

# ════════════════════════════════════════════════════════════════
# 【关键】导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from .overrides.metrics import TransientPhaseMetric  # noqa: F401


class MultiWalkerTransientEnv(BaseCustomizedEnv):
    """
    MultiWalker 暂态定制环境
    
    提供：
    - 扩展观测空间（package_weight, outage_status, 角速度/角加速度, 系统阶段）
    - 暂态判定器（基于震荡衰减和三阶导数）
    - 事件系统（重量变化、outage）
    """
    
    # 类属性：直接指定配置类
    default_config_cls = TransientEnvConfig
    
    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint
        from mmarl.framework.core.runtime.entrypoints.sweep import BaseSweepEntrypoint
        
        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
            sweep=BaseSweepEntrypoint,
        )


__all__ = [
    "MultiWalkerTransientEnv",
    "TransientEnvConfig",
    "TransientEnvRunConfig",
]

