"""
Episode 完全可控比率指标

统计 Episode 结束时的完全可控比率。
如果电压越限百分比 <= 1e-3，则返回 1.0（完全可控），否则返回 0.0。
"""

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING
import numpy as np

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetricParams,
    StatisticsConfig,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.base_metric import (
    MapdnBaseMetric,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.mapdn.mmarl.metrics.base_metric import (
        MapdnStepTransition,
    )


@dataclass
class EpisodeControllableRatioParams(BaseMetricParams):
    """Episode 完全可控比率指标参数配置"""
    pass


class EpisodeControllableRatioMetric(MapdnBaseMetric):
    """
    Episode 完全可控比率指标

    统计 Episode 结束时的完全可控比率。
    如果电压越限百分比 <= 1e-3，则返回 1.0（完全可控），否则返回 0.0。
    每 step 收集数据到临时列表，episode 结束时取最后一个值（对应原版的"结束时刻"逻辑）。
    """

    # Episode-level metric：在 reset 时保留数据，避免被清空
    preserve_on_reset: bool = True

    def __init__(
        self,
        params: EpisodeControllableRatioParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "episode_controllable_ratio",
    ) -> None:
        """
        初始化 EpisodeControllableRatioMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg", "sum", "freq_larger_than"],
                freq_larger_than_args={"start_at": 0, "end_at": 1, "step": 0.1},
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

        # 临时存储 episode 内的完全可控比率数据
        self._episode_values: list[float] = []

    def after_step(
        self, transition: "MapdnStepTransition"
    ) -> float | None:  # type: ignore[override]
        """
        收集 step-level 完全可控比率数据到临时列表

        :param transition: Step 转换数据结构（MAPDN 专用类型）
        :return: None，不在此处记录到 _data
        """
        root_env = transition.env.root_env
        if not hasattr(root_env, "powergrid") or root_env.powergrid is None:
            return None

        powergrid = root_env.powergrid
        if not hasattr(powergrid, "res_bus"):
            return None

        # 获取电压数据（标幺值）
        voltages = powergrid.res_bus["vm_pu"]
        if voltages is None or len(voltages) == 0:
            return None

        # 获取电压上下限（从环境配置中获取）
        v_upper = getattr(root_env, "v_upper", 1.05)
        v_lower = getattr(root_env, "v_lower", 0.95)

        # 计算电压越限百分比
        # 参考 voltage_control_env.py:768-770
        v = voltages.sort_index().to_numpy(copy=True) if hasattr(voltages, "sort_index") else np.array(voltages)
        percent_of_v_out_of_control = (
            np.sum(v < v_lower) + np.sum(v > v_upper)
        ) / v.shape[0]

        # 计算完全可控比率
        # 参考 voltage_control_env.py:776-778
        totally_controllable_ratio = (
            0.0 if percent_of_v_out_of_control > 1e-3 else 1.0
        )

        # 存储到临时列表，不记录到 _data
        self._episode_values.append(float(totally_controllable_ratio))
        return None

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时取最后一个值并记录

        :param episode_stats: 包含 episode 统计信息的字典
        """
        if self._episode_values:
            # 取最后一个值（对应原版的"结束时刻"逻辑）
            last_value = self._episode_values[-1]
            self._data.append(float(last_value))
            # 清空临时列表，准备下一个 episode
            self._episode_values.clear()

    def reset(self) -> None:
        """
        重置内部状态

        清空临时存储的 episode 数据。
        父类的 reset() 会根据 preserve_on_reset 标志处理 _data。
        """
        self._episode_values.clear()
        super().reset()
