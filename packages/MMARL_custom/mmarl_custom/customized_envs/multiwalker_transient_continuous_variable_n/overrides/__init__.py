"""
可变 Agent 数量环境 Override 模块

复用 multiwalker_transient_continuous 的 Override 配置。
实际配置在 entrypoint.py 中通过 ContinuousOverrideConfig 完成。
"""

# ════════════════════════════════════════════════════════════════
# 导出父类的 Override 配置（供参考）
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides import (
    ContinuousOverrideConfig,
)

__all__ = [
    "ContinuousOverrideConfig",
]
