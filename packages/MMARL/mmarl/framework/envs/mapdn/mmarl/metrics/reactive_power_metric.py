"""
无功功率指标

统计无功功率总和。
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
class ReactivePowerParams(BaseMetricParams):
    """无功功率指标参数配置"""
    pass


class ReactivePowerMetric(MapdnBaseMetric):
    """
    无功功率指标

    统计无功功率总和。
    从 root_env.powergrid.load["q_mvar"] 获取负载的无功功率。
    """

    def __init__(
        self,
        params: ReactivePowerParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "reactive_power",
    ) -> None:
        """
        初始化 ReactivePowerMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg", "sum"],
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: MapdnStepTransition) -> float | None:
        """
        从 env.root_env.powergrid 中获取无功功率总和

        :param transition: Step 转换数据结构（MAPDN 专用类型）
        :return: 无功功率总和，如果无法获取则返回 None
        """
        root_env = transition.env.root_env
        if not hasattr(root_env, "powergrid") or root_env.powergrid is None:
            return None

        powergrid = root_env.powergrid
        if not hasattr(powergrid, "load"):
            return None

        # 获取负载的无功功率
        q_mvar = powergrid.load["q_mvar"]
        if q_mvar is None or len(q_mvar) == 0:
            return None

        # 计算无功功率总和（绝对值）
        return float(np.abs(q_mvar).sum())

