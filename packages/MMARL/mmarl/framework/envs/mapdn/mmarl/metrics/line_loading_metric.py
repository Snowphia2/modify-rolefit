"""
线路负载指标

统计线路负载率。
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
class LineLoadingParams(BaseMetricParams):
    """线路负载指标参数配置"""
    pass


class LineLoadingMetric(MapdnBaseMetric):
    """
    线路负载指标

    统计线路负载率。
    从 root_env.powergrid.line 获取线路数据。
    """

    def __init__(
        self,
        params: LineLoadingParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "line_loading",
    ) -> None:
        """
        初始化 LineLoadingMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg", "sum", "max"],
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: MapdnStepTransition) -> float | None:
        """
        从 env.root_env.powergrid 中获取线路负载率

        :param transition: Step 转换数据结构（MAPDN 专用类型）
        :return: 线路负载率的平均值，如果无法获取则返回 None
        """
        root_env = transition.env.root_env
        if not hasattr(root_env, "powergrid") or root_env.powergrid is None:
            return None

        powergrid = root_env.powergrid
        if not hasattr(powergrid, "line"):
            return None

        # 尝试获取线路负载率（如果存在）
        # 注意：具体的数据结构可能因 MAPDN 版本而异
        line = powergrid.line
        if line is None:
            return None

        # 尝试获取线路功率或负载率
        # 如果存在 "loading_percent" 或类似字段，使用它
        if hasattr(line, "loading_percent"):
            loadings = line["loading_percent"]
            if loadings is not None and len(loadings) > 0:
                return float(np.abs(loadings).mean())

        # 如果不存在 loading_percent，尝试从功率和容量计算
        # 这里返回 None，表示暂时无法获取
        return None

