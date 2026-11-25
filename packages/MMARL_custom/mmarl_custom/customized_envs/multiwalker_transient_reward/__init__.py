"""
MultiWalker 暂态奖励环境

基于 multiwalker_transient 的稳态判定系统，
实现 PDF 中描述的"环节 3：阶段化动态奖励"。

核心特性：
- 复用 multiwalker_transient 的稳态判定和扩展观测
- 完整覆写 scroll_subroutine()，剔除原有角度奖励
- 叠加阶段化动态奖励（稳态/暂态/崩溃）
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import TransientRewardEnvConfig, TransientRewardRunConfig

# ════════════════════════════════════════════════════════════════
# 【关键】导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)


class MultiWalkerTransientRewardEnv(BaseCustomizedEnv):
    """
    MultiWalker 暂态奖励定制环境
    
    在 multiwalker_transient 基础上：
    - 使用阶段化动态奖励替代原有角度奖励
    - 根据 system_phase_code 选择不同的奖励策略
    """
    
    # 类属性：直接指定配置类
    default_config_cls = TransientRewardRunConfig
    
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
    "MultiWalkerTransientRewardEnv",
    "TransientRewardEnvConfig",
    "TransientRewardRunConfig",
]

