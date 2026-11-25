"""
Render 数据收集器模块

提供 RenderDataCollector 抽象基类，允许在 render 过程中注入自定义数据收集逻辑。
"""

from mmarl.framework.core.runtime.plugins.optional.render.base_render_collector import (
    BaseRenderDataCollector,
    RenderStepContext,
)

__all__ = [
    "BaseRenderDataCollector",
    "RenderStepContext",
]


