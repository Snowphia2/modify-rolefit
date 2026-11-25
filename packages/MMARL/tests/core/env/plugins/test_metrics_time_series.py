"""TimeSeriesMetric 相关测试"""

from typing import cast

import pytest

from mmarl.framework.core.env.plugins.core.metrics.time_series_metric import (
    TimeSeriesMetric,
    TimeSeriesMetricParams,
    RankGroupedTimeSeriesParams,
    RankGroupedTimeSeriesMetric,
)
from mmarl.framework.core.env.plugins.core.metrics.base_metric import RankGroup, StepTransition
from mmarl.framework.core.env.interface_base import MMARLEnvInterfaceBase


class DummyEnv:
    def __init__(self, env_rank: int = 0):
        self.env_rank = env_rank
        self.current_step = 5


class DummyTimeSeriesMetric(TimeSeriesMetric):
    def after_step(self, transition: StepTransition):
        return 2.0


def _transition(step_value: int | None = None, env_rank: int = 0):
    info = {"step": step_value} if step_value is not None else {}
    return StepTransition(
        observations=[],
        share_observations=[],
        rewards=[],
        dones=[],
        infos=[info],
        action_available=None,
        env=cast(MMARLEnvInterfaceBase, DummyEnv(env_rank=env_rank)),
    )


def test_time_series_metric_collects_steps_from_info():
    metric = DummyTimeSeriesMetric(params=TimeSeriesMetricParams(max_steps=10), name="ts")

    metric.step(_transition(step_value=3))
    metric.step(_transition(step_value=4))

    ts_data = metric.get_time_series_data()
    assert ts_data[3] == 2.0
    assert ts_data[4] == 2.0


def test_rank_grouped_time_series_duplicate_rank_raises():
    params = RankGroupedTimeSeriesParams(
        groups=[RankGroup(name="a", ranks=[0]), RankGroup(name="b", ranks=[0])],
    )

    with pytest.raises(ValueError):
        RankGroupedTimeSeriesMetric(params=params, name="ts")
