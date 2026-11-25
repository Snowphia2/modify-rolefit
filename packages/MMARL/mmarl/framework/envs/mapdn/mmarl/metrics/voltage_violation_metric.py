"""
电压违规指标

统计电压违规次数（超出 [v_lower, v_upper] 范围）。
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
class VoltageViolationParams(BaseMetricParams):
    """电压违规指标参数配置"""
    pass


class VoltageViolationMetric(MapdnBaseMetric):
    """
    电压违规指标

    统计电压违规次数（超出 [v_lower, v_upper] 范围）。
    从 root_env.powergrid.res_bus["vm_pu"] 获取电压数据，并与配置的上下限比较。
    """

    def __init__(
        self,
        params: VoltageViolationParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "voltage_violation",
    ) -> None:
        """
        初始化 VoltageViolationMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "sum"],
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: MapdnStepTransition) -> float | None:
        """
        从 env.root_env.powergrid 中获取电压违规次数

        :param transition: Step 转换数据结构（MAPDN 专用类型）
        :return: 违规的节点数量，如果无法获取则返回 None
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
        env_cfg = transition.env.args if hasattr(transition.env, "args") else None
        v_upper = 1.05  # 默认值
        v_lower = 0.95  # 默认值
        if env_cfg is not None:
            v_upper = getattr(env_cfg, "v_upper", v_upper)
            v_lower = getattr(env_cfg, "v_lower", v_lower)

        # 计算违规节点数量（超出上下限）
        violations = np.sum((voltages < v_lower) | (voltages > v_upper))
        return float(violations)

