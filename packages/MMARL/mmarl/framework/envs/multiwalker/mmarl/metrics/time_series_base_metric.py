"""
MultiWalker TimeSeries Metric 基类

提供 MultiWalker 环境专用的 TimeSeries Metric 基类，结合 TimeSeriesMetric 和 MultiWalkerBaseMetric。
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

from mmarl.framework.core.env.plugins.core.metrics.time_series_metric import (
    TimeSeriesMetric,
    TimeSeriesMetricParams,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
    MultiWalkerBaseMetric,
    MultiWalkerStepTransition,
)


@dataclass
class MultiWalkerTimeSeriesParams(TimeSeriesMetricParams):
    """MultiWalker TimeSeries Metric 参数配置"""

    pass


class MultiWalkerTimeSeriesMetric(TimeSeriesMetric, MultiWalkerBaseMetric):
    """
    MultiWalker TimeSeries Metric 基类

    结合 TimeSeriesMetric 的时序数据存储功能和 MultiWalkerBaseMetric 的类型支持。
    所有 MultiWalker 的 TimeSeries Metric 都应继承此类。

    使用方式：
        class MyTSMetric(MultiWalkerTimeSeriesMetric):
            def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
                root_env = transition.env.root_env
                return root_env.package.some_value
    """

    def __init__(
        self,
        params: MultiWalkerTimeSeriesParams | None = None,
        statistics_config: Any = None,
        name: str = "",
    ) -> None:
        """
        初始化 MultiWalkerTimeSeriesMetric

        :param params: 参数配置
        :param statistics_config: 统计配置
        :param name: Metric 名称
        """
        # 调用 TimeSeriesMetric 的初始化
        TimeSeriesMetric.__init__(
            self,
            params=params,
            statistics_config=statistics_config,
            name=name,
        )

    @abstractmethod
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:  # type: ignore[override]
        """
        每个 step 结束时调用，提取并返回一个数据值

        子类必须实现此方法以实现具体的统计逻辑。

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: 要统计的数据值，或 None 跳过本次记录
        """
        pass

    def step(self, transition: MultiWalkerStepTransition) -> None:  # type: ignore[override]
        """
        公共接口：处理一个 step 的数据采集

        重写 step 方法以正确处理 MultiWalkerStepTransition 类型。

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        """
        # 调用子类实现的 after_step（传入 MultiWalkerStepTransition）
        value = self.after_step(transition)

        if value is not None:
            # 存储到原始数据（用于统计）
            self._data.append(value)

            # 存储到时序数据（用于绘图）
            current_step = self._get_current_step(transition)
            if current_step is not None:
                self._time_series.add_value(current_step, value)

    def _get_current_step(self, transition: MultiWalkerStepTransition) -> int | None:
        """
        从 transition 中获取当前 step 号

        优先从 infos 中获取，回退到环境属性。

        :param transition: Step 转换数据结构
        :return: 当前 step 号，如果无法获取则返回 None
        """
        # 优先从 infos 中获取（第一个 agent 的 info）
        if transition.infos and len(transition.infos) > 0:
            info = transition.infos[0]
            if isinstance(info, dict):
                # 尝试多种常见的 step 字段名
                for key in ["step", "current_step", "timestep", "t"]:
                    if key in info:
                        return int(info[key])

        # 回退：从环境属性获取
        env = transition.env
        if hasattr(env, "current_step"):
            return int(env.current_step)
        if hasattr(env, "_step"):
            return int(env._step)
        if hasattr(env, "cur_step"):
            return int(env.cur_step)

        # 最后回退：从 root_env 获取
        if hasattr(env, "root_env") and env.root_env is not None:
            root_env = env.root_env
            if hasattr(root_env, "current_step"):
                return int(root_env.current_step)
            if hasattr(root_env, "_step"):
                return int(root_env._step)
            if hasattr(root_env, "cur_step"):
                return int(root_env.cur_step)

        return None
