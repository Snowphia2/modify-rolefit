"""
MAPDN Render 数据收集器模块

提供 MAPDN 环境的诊断数据收集能力，对接 BaseRenderDataCollector 协议。
"""

from .mapdn_diagnostics_collector import (
    MapdnDiagnosticsCollector,
    MapdnDiagnosticsConfig,
)

__all__ = [
    "MapdnDiagnosticsCollector",
    "MapdnDiagnosticsConfig",
]
