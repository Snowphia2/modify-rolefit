"""
电压偏差指标

统计电压偏差（离额定电压的距离）。
"""

from dataclasses import dataclass
import numpy as np

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetricParams,
    StatisticsConfig,
)
from mmarl.framework.envs.mapdn.mmarl.metrics.base_metric import (
    MapdnBaseMetric,
    MapdnStepTransition,
)


@dataclass
class VoltageDeviationParams(BaseMetricParams):
    """电压偏差指标参数配置"""
    pass


class VoltageDeviationMetric(MapdnBaseMetric):
    """
    电压偏差指标

    统计电压偏差（离额定电压的距离）。
    从 root_env.powergrid.res_bus["vm_pu"] 获取电压数据。
    """

    def __init__(
        self,
        params: VoltageDeviationParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "voltage_deviation",
    ) -> None:
        """
        初始化 VoltageDeviationMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg", "sum", "freq_larger_than"],
                freq_larger_than_args={"start_at": 0, "end_at": 0.1, "step": 0.01},
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: MapdnStepTransition) -> float | None:
        """
        从 env.root_env.powergrid 中获取电压偏差

        :param transition: Step 转换数据结构（MAPDN 专用类型）
        :return: 电压偏差的平均值，如果无法获取则返回 None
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

        # 计算电压偏差（离额定电压 1.0 的距离）
        voltage_deviations = np.abs(voltages - 1.0)
        return float(np.mean(voltage_deviations))

