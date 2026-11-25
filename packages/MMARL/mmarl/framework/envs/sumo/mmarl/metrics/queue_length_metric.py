"""
队列长度指标

统计所有交通信号灯的平均队列长度。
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
class QueueLengthParams(BaseMetricParams):
    """队列长度指标参数配置"""
    pass


class QueueLengthMetric(SumoBaseMetric):
    """
    队列长度指标

    统计所有交通信号灯的平均队列长度。
    从 root_env.traffic_signals 获取数据。
    """

    def __init__(
        self,
        params: QueueLengthParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "queue_length",
    ) -> None:
        """
        初始化 QueueLengthMetric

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
        从 env.root_env.traffic_signals 中获取平均队列长度

        :param transition: Step 转换数据结构（SUMO 专用类型）
        :return: 平均队列长度，如果无法获取则返回 None
        """
        root_env = transition.env.root_env
        if not hasattr(root_env, "traffic_signals"):
            return None

        traffic_signals = root_env.traffic_signals
        if traffic_signals is None or len(traffic_signals) == 0:
            return None

        # 获取所有交通信号灯的队列长度
        sumo = root_env.sumo  # type: ignore[assignment]
        queue_lengths = []
        for ts_id, ts in traffic_signals.items():
            # 获取每个车道的队列长度
            lanes = ts.lanes
            for lane_id in lanes:
                # 使用 traci 获取车道上的车辆数量（作为队列长度的近似）
                vehicles_on_lane = sumo.lane.getLastStepVehicleNumber(lane_id)  # type: ignore[attr-defined]
                queue_lengths.append(vehicles_on_lane)

        if len(queue_lengths) == 0:
            return None

        # 返回平均队列长度
        return float(sum(queue_lengths) / len(queue_lengths))

