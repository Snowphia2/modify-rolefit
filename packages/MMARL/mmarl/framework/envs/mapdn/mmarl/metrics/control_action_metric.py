"""
控制动作指标

统计控制动作的统计信息（均值、方差）。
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
class ControlActionParams(BaseMetricParams):
    """控制动作指标参数配置"""
    pass


class ControlActionMetric(MapdnBaseMetric):
    """
    控制动作指标

    统计控制动作的统计信息（均值、方差）。
    从 transition 的 observations 或直接从环境获取控制动作。
    """

    def __init__(
        self,
        params: ControlActionParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "control_action",
    ) -> None:
        """
        初始化 ControlActionMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg", "sum", "std"],
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    def after_step(self, transition: MapdnStepTransition) -> float | None:
        """
        从 transition 中获取控制动作的统计信息

        注意：MAPDN 的控制动作通常包含在观测中，或者可以从 root_env 获取。
        这里我们尝试从多个来源获取。

        :param transition: Step 转换数据结构（MAPDN 专用类型）
        :return: 控制动作的均值，如果无法获取则返回 None
        """
        # 尝试从 root_env 获取控制动作
        root_env = transition.env.root_env
        if hasattr(root_env, "last_actions") and root_env.last_actions is not None:
            actions = np.array(root_env.last_actions)
            if len(actions) > 0:
                return float(np.abs(actions).mean())

        # 如果无法从 root_env 获取，尝试从观测中提取
        # MAPDN 的观测中可能包含控制动作信息
        # 这里返回 None，表示暂时无法获取
        # 实际使用时可能需要根据 MAPDN 的具体实现调整
        return None

