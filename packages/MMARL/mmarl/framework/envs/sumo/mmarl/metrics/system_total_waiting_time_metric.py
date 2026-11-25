"""
系统总等待时间指标

统计每个 step 的系统总等待时间（所有车辆等待时间之和）。
数据来源：SUMO 环境 info 中的 system_total_waiting_time 字段。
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
class SystemTotalWaitingTimeParams(BaseMetricParams):
    """系统总等待时间指标参数配置"""

    pass


class SystemTotalWaitingTimeMetric(SumoBaseMetric):
    """
    系统总等待时间指标

    统计每个 step 的系统总等待时间（所有车辆等待时间之和）。
    从 info["system_total_waiting_time"] 获取数据。

    与 WaitingTimeMetric（平均等待时间）不同，本指标统计的是总和。
    """

    def __init__(
        self,
        params: SystemTotalWaitingTimeParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "system_total_waiting_time",
    ) -> None:
        """
        初始化 SystemTotalWaitingTimeMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            # ════════════════════════════════════════════════════════════════
            # 默认统计配置：与 ARCHIVED eval.py 保持一致
            # freq_larger_than_args: 0 ~ 10000, step=500
            # ════════════════════════════════════════════════════════════════
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg", "sum", "max", "min", "freq_larger_than"],
                freq_larger_than_args={"start_at": 0, "end_at": 10000, "step": 500},
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: SumoStepTransition) -> float | None:
        """
        从 info 中获取系统总等待时间

        :param transition: Step 转换数据结构（SUMO 专用类型）
        :return: 系统总等待时间，如果无法获取则返回 None
        """
        # ════════════════════════════════════════════════════════════════
        # 从 info 字典获取系统级数据
        # system_total_waiting_time 是系统级信息，所有 agent 的 info 中值相同
        # ════════════════════════════════════════════════════════════════
        if not transition.infos:
            return None

        # 取第一个 agent 的 info（系统级信息所有 agent 相同）
        info = transition.infos[0]
        system_total_waiting_time = info.get("system_total_waiting_time")

        if system_total_waiting_time is None:
            return None

        return float(system_total_waiting_time)
