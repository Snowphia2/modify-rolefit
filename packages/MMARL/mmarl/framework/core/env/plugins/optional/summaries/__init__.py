"""
Summary 系统模块

提供 Summary 基类和配置规范，用于在 eval 完成后生成自定义报告。
"""

from mmarl.framework.core.env.plugins.optional.summaries.base_summary import (
    BaseSummary,
    BaseSummaryParams,
    SummarySpec,
)

__all__ = [
    "BaseSummary",
    "BaseSummaryParams",
    "SummarySpec",
]
