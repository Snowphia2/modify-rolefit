"""
SUMO TimeSeries Metric 基类

提供 SUMO 环境专用的 TimeSeries Metric 基类，结合 TimeSeriesMetric 和 SumoBaseMetric。
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

from mmarl.framework.core.env.plugins.core.metrics.time_series_metric import (
    TimeSeriesMetric,
    TimeSeriesMetricParams,
)
from mmarl.framework.envs.sumo.mmarl.metrics.base_metric import (
    SumoBaseMetric,
    SumoStepTransition,
)


@dataclass
class SumoTimeSeriesParams(TimeSeriesMetricParams):
    """SUMO TimeSeries Metric 参数配置"""

    pass


class SumoTimeSeriesMetric(TimeSeriesMetric, SumoBaseMetric):
    """
    SUMO TimeSeries Metric 基类

    结合 TimeSeriesMetric 的时序存储能力和 SumoBaseMetric 的类型支持。
    """

    def __init__(
        self,
        params: SumoTimeSeriesParams | None = None,
        statistics_config: Any = None,
        name: str = '',
    ) -> None:
        TimeSeriesMetric.__init__(
            self,
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    @abstractmethod
    def after_step(self, transition: SumoStepTransition) -> float | None:  # type: ignore[override]
        """每个 step 结束时调用，提取并返回一个数据值"""
        pass

    def step(self, transition: SumoStepTransition) -> None:  # type: ignore[override]
        """处理一个 step 的数据采集，并同步记录时序值"""
        value = self.after_step(transition)
        if value is None:
            return

        self._data.append(value)
        current_step = self._get_current_step(transition)
        if current_step is not None:
            self._time_series.add_value(current_step, value)

    def _get_current_step(self, transition: SumoStepTransition) -> int | None:
        """优先从 info 获取 step，回退到环境和 root_env 属性"""
        if transition.infos:
            info = transition.infos[0]
            if isinstance(info, dict):
                for key in ['step', 'current_step', 'timestep', 't']:
                    if key in info:
                        return int(info[key])

        env = transition.env
        for attr in ['current_step', '_step', 'cur_step']:
            if hasattr(env, attr):
                return int(getattr(env, attr))

        if hasattr(env, 'root_env') and env.root_env is not None:
            root_env = env.root_env
            for attr in ['current_step', '_step', 'cur_step', 'sim_step']:
                if hasattr(root_env, attr):
                    return int(getattr(root_env, attr))

        return None
