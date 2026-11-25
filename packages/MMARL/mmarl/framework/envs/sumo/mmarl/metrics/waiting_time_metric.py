"""
等待时间指标

统计所有车辆的平均等待时间。
"""

from dataclasses import dataclass

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetricParams,
    StatisticsConfig,
)
from mmarl.framework.envs.sumo.mmarl.metrics.base_metric import (
    SumoBaseMetric,
    SumoStepTransition,
)


@dataclass
class WaitingTimeParams(BaseMetricParams):
    """等待时间指标参数配置"""
    pass


class WaitingTimeMetric(SumoBaseMetric):
    """
    等待时间指标

    统计所有车辆的平均等待时间。
    从 root_env.sumo.vehicle.getWaitingTime() 获取数据。
    """

    def __init__(
        self,
        params: WaitingTimeParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "waiting_time",
    ) -> None:
        """
        初始化 WaitingTimeMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg", "sum", "max", "min"],
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: SumoStepTransition) -> float | None:
        """
        从 env.root_env.sumo 中获取平均等待时间

        :param transition: Step 转换数据结构（SUMO 专用类型）
        :return: 平均等待时间，如果无法获取则返回 None
        """
        sumo = transition.env.root_env.sumo  # type: ignore[assignment]
        vehicle_ids = sumo.vehicle.getIDList()  # type: ignore[attr-defined]

        if len(vehicle_ids) == 0:
            return None

        # 获取所有车辆的等待时间
        waiting_times = []
        for veh_id in vehicle_ids:
            waiting_time = sumo.vehicle.getWaitingTime(veh_id)  # type: ignore[attr-defined]
            waiting_times.append(waiting_time)

        if len(waiting_times) == 0:
            return None

        # 返回平均等待时间
        return float(sum(waiting_times) / len(waiting_times))

