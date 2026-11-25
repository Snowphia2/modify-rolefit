"""
Debug 模块：调试模式支持

提供：
- DebugStepContext / DebugEpisodeContext：调试上下文数据类
- BaseDebugHandler：调试处理器基类
- BaseDebugSession：脚本化调试会话基类
"""

from mmarl.framework.core.runtime.plugins.optional.debug.context import (
    DebugStepContext,
    DebugEpisodeContext,
)
from mmarl.framework.core.runtime.plugins.optional.debug.base_handler import BaseDebugHandler
from mmarl.framework.core.runtime.plugins.optional.debug.session import BaseDebugSession

# 别名：用户可以直接使用 DebugSession
DebugSession = BaseDebugSession

__all__ = [
    "DebugStepContext",
    "DebugEpisodeContext",
    "BaseDebugHandler",
    "BaseDebugSession",
    "DebugSession",
]
