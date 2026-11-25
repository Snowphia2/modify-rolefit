"""
Phase TimeSeries Metric

从 root_env.system_phase_code 提取阶段编码，按 step 存储用于时序图着色。

设计：
- 继承 MultiWalkerTimeSeriesMetric
- 从 root_env.system_phase_code 获取 phase 编码（0=steady, 1=transient, 2=collapse）
- 用于在时序图上按 phase 分段着色
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mmarl.framework.envs.multiwalker.mmarl.metrics.time_series_base_metric import (
    MultiWalkerTimeSeriesMetric,
    MultiWalkerTimeSeriesParams,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
        MultiWalkerStepTransition,
    )


# ════════════════════════════════════════════════════════════════
# 【参数配置】
# ════════════════════════════════════════════════════════════════


@dataclass
class PhaseTSParams(MultiWalkerTimeSeriesParams):
    """
    Phase TimeSeries Metric 参数配置

    继承 MultiWalkerTimeSeriesParams，当前无额外参数。
    """

    pass


# ════════════════════════════════════════════════════════════════
# 【Phase TimeSeries Metric】
# ════════════════════════════════════════════════════════════════


class PhaseTSMetric(MultiWalkerTimeSeriesMetric):
    """
    Phase TimeSeries Metric

    从 root_env.system_phase_code 获取阶段编码：
    - 0: steady（稳态）
    - 1: transient（暂态）
    - 2: collapse（崩溃）

    用于在时序图上按 phase 分段着色，直观展示稳态→暂态→稳态的过渡。
    """

    def after_step(self, transition: "MultiWalkerStepTransition") -> float | None:
        """
        从 env.root_env 中提取 system_phase_code

        :param transition: Step 转换数据结构
        :return: phase_code（0/1/2），如果无法获取则返回 None
        """
        root_env = transition.env.root_env

        # 检查 root_env 是否有 system_phase_code 属性
        if not hasattr(root_env, "system_phase_code"):
            return None

        phase_code = getattr(root_env, "system_phase_code", None)
        if phase_code is None:
            return None

        # 返回 float（TimeSeriesMetric 要求）
        return float(phase_code)


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════


__all__ = [
    "PhaseTSMetric",
    "PhaseTSParams",
]
