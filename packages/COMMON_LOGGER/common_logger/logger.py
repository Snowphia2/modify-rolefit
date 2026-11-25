"""
统一 Logger 模块

使用 Rich 提供彩色、格式化的日志输出，支持运行时动态设置日志级别。

设计原则：
- 单一职责：只负责 logger 配置和获取
- 独立 logger 实例：每个 logger 有自己的 handler，避免全局配置污染
- 模块级 logger：每个模块使用独立的 logger（通过 __name__ 标识）
- 独立 package：避免包之间的反向依赖
- 消除特殊情况：不使用 basicConfig()，不依赖全局配置

使用方式：
┌─────────────────────────────────────────────────────────────┐
│  方式 1（推荐）：自动推断模块名                              │
│    from common_logger import get_logger                     │
│    logger = get_logger()  # 自动使用当前模块的 __name__    │
│    logger.debug("调试信息")                                 │
│                                                              │
│  方式 2（显式指定）：传入模块名                              │
│    from common_logger import get_logger                     │
│    logger = get_logger(__name__, "DEBUG")                   │
│    logger.info("重要信息")                                  │
│                                                              │
│  方式 3（快速测试）：使用默认 logger（不推荐生产环境）       │
│    from common_logger import logger                         │
│    logger.debug("快速测试")                                 │
└─────────────────────────────────────────────────────────────┘

架构设计：
┌─────────────────────────────────────────────────────────────┐
│  get_logger(name, level)                                    │
│    ├── 自动推断模块名（name=None 时）                       │
│    ├── 创建独立的 logger 实例                               │
│    ├── 添加独立的 RichHandler（不影响其他 logger）          │
│    ├── 设置 propagate=False（不传播到 root logger）         │
│    └── 返回完全独立的 logger                                │
└─────────────────────────────────────────────────────────────┘

好品味：
- 消除全局状态：每个 logger 独立配置
- 消除覆盖风险：不使用 basicConfig()
- 简洁性：一行代码即可使用
"""

import logging
from typing import Literal

# ═══════════════════════════════════════════════════════════════
# 支持的日志级别
# ═══════════════════════════════════════════════════════════════
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

# ═══════════════════════════════════════════════════════════════
# 共享的 Rich Console（避免重复创建）
# ═══════════════════════════════════════════════════════════════
_shared_console = None


def _get_shared_console():
    """获取共享的 Rich Console（懒加载，单例）"""
    global _shared_console
    if _shared_console is not None:
        return _shared_console

    try:
        from rich.console import Console
        from rich.theme import Theme

        # ═══════════════════════════════════════════════════════════════
        # 自定义主题：为不同日志级别定义颜色
        # ═══════════════════════════════════════════════════════════════
        theme = Theme(
            {
                "logging.level.debug": "dim blue",  # DEBUG: 蓝色（较暗）
                "logging.level.info": "bold blue",  # INFO: 蓝色（加粗）
                "logging.level.warning": "bold yellow",  # WARNING: 黄色（加粗）
                "logging.level.error": "bold red",  # ERROR: 红色（加粗）
                "logging.level.critical": "bold red blink",  # CRITICAL: 红色（加粗闪烁）
            }
        )

        _shared_console = Console(theme=theme, force_terminal=True)
        return _shared_console
    except ImportError:
        return None


def get_logger(name: str | None = None, log_level: str = "INFO") -> logging.Logger:
    """
    获取独立配置的 logger（不影响全局 root logger 或其他 logger）

    每个 logger 都有自己的 RichHandler，互不干扰，完全隔离。

    设计亮点：
    - 不使用 basicConfig()：避免全局配置污染
    - 独立 handler：每个 logger 有自己的 handler
    - propagate=False：不传播到 root logger
    - 幂等性：多次调用返回同一个 logger，不重复配置
    - 自动推断模块名：name=None 时自动使用调用者的 __name__

    示例：
    ```python
    from common_logger import get_logger

    # 方式 1（推荐）：自动推断模块名
    logger = get_logger()  # 自动使用当前模块的 __name__
    logger.debug("调试信息")

    # 方式 2：显式指定模块名
    logger = get_logger(__name__, "DEBUG")
    logger.info("重要信息")
    ```

    :param name: logger 名称（None 时自动推断调用者的 __name__）
    :param log_level: 日志级别（DEBUG/INFO/WARNING/ERROR/CRITICAL），默认 INFO
    :return: 独立配置的 logging.Logger 实例
    """
    # ═══════════════════════════════════════════════════════════════
    # 自动推断调用者的模块名（如果 name 未指定）
    # ═══════════════════════════════════════════════════════════════
    if name is None:
        import inspect

        frame = inspect.currentframe()
        if frame and frame.f_back:
            name = frame.f_back.f_globals.get("__name__", "root")
        else:
            name = "root"
    # ═══════════════════════════════════════════════════════════════
    # 获取 logger 实例
    # ═══════════════════════════════════════════════════════════════
    logger = logging.getLogger(name)

    # ═══════════════════════════════════════════════════════════════
    # 幂等性检查：如果已经配置过（有 handler），直接返回
    # ═══════════════════════════════════════════════════════════════
    if logger.handlers:
        return logger

    # ═══════════════════════════════════════════════════════════════
    # 配置 logger
    # ═══════════════════════════════════════════════════════════════
    logger.setLevel(log_level.upper())
    logger.propagate = False  # 不传播到 root logger（关键：避免全局污染）

    # ═══════════════════════════════════════════════════════════════
    # 创建 handler（优先使用 RichHandler）
    # ═══════════════════════════════════════════════════════════════
    console = _get_shared_console()

    if console is not None:
        # 使用 RichHandler
        try:
            from rich.logging import RichHandler

            handler = RichHandler(
                console=console,  # 使用共享 console（避免重复创建）
                rich_tracebacks=True,  # 格式化 traceback
                show_path=True,  # 显示文件路径
                show_time=True,  # 显示时间戳
                markup=True,  # 允许在日志消息中使用 Rich markup
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
        except ImportError:
            # RichHandler 导入失败，回退到标准 handler
            handler = _create_standard_handler()
    else:
        # Rich 未安装，使用标准 handler
        handler = _create_standard_handler()

    # ═══════════════════════════════════════════════════════════════
    # 添加 handler 到 logger
    # ═══════════════════════════════════════════════════════════════
    logger.addHandler(handler)

    return logger


def _create_standard_handler() -> logging.Handler:
    """创建标准 StreamHandler（Rich 未安装时使用）"""
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="[%X]",
        )
    )
    return handler


# ═══════════════════════════════════════════════════════════════
# 向后兼容的函数（保留旧接口）
# ═══════════════════════════════════════════════════════════════


def setup_logger(log_level: str = "INFO") -> None:
    """
    【已废弃】向后兼容函数，不再推荐使用

    新代码请直接使用 get_logger(name, log_level)

    :param log_level: 日志级别（已忽略，由 get_logger 控制）
    """
    pass  # 空实现，保留接口避免旧代码报错


def set_and_get_logger(name: str, log_level: str = "DEBUG") -> logging.Logger:
    """
    【已废弃】向后兼容函数，不再推荐使用

    新代码请直接使用 get_logger(name, log_level)
    """
    return get_logger(name, log_level)


# ═══════════════════════════════════════════════════════════════
# 默认 logger 实例（用于快速测试，不推荐生产环境使用）
# ═══════════════════════════════════════════════════════════════
logger = get_logger("common_logger.default", "DEBUG")


if __name__ == "__main__":
    # ═══════════════════════════════════════════════════════════════
    # 示例 1：最简单用法（自动推断模块名）
    # ═══════════════════════════════════════════════════════════════
    logger_auto = get_logger()  # 自动使用 __main__
    logger_auto.debug("调试信息（自动推断模块名）")
    logger_auto.info("重要信息（自动推断模块名）")

    # ═══════════════════════════════════════════════════════════════
    # 示例 2：显式指定模块名（传统方式）
    # ═══════════════════════════════════════════════════════════════
    logger_explicit = get_logger(__name__, "DEBUG")
    logger_explicit.debug("调试信息")
    logger_explicit.info("重要信息")
    logger_explicit.warning("警告信息")
    logger_explicit.error("错误信息")
    logger_explicit.critical("严重错误信息")

    # ═══════════════════════════════════════════════════════════════
    # 示例 3：使用默认 logger（快速测试）
    # ═══════════════════════════════════════════════════════════════
    from common_logger import logger

    logger.debug("使用默认 logger（快速测试）")
    logger.info("注意：默认 logger 所有模块共享同一个名字")

    # ═══════════════════════════════════════════════════════════════
    # 示例 4：多个独立 logger 互不干扰
    # ═══════════════════════════════════════════════════════════════
    logger1 = get_logger("module1", "DEBUG")
    logger2 = get_logger("module2", "WARNING")  # 只显示 WARNING 及以上

    logger1.debug("module1 的调试信息（会显示）")
    logger2.debug("module2 的调试信息（不会显示，因为级别是 WARNING）")
    logger2.warning("module2 的警告信息（会显示）")

    # ═══════════════════════════════════════════════════════════════
    # 示例 5：验证独立性（多次调用返回同一个 logger）
    # ═══════════════════════════════════════════════════════════════
    logger3 = get_logger("module3", "INFO")
    logger3_again = get_logger("module3", "DEBUG")  # 不会重复配置
    assert logger3 is logger3_again
    logger3.info("验证：多次调用返回同一个 logger")
