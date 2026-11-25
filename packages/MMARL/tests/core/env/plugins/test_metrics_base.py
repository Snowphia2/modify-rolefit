"""BaseMetric 与 RankGroupedMetric 基础测试"""

from dataclasses import dataclass
from typing import cast
import pytest

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetric,
    BaseMetricParams,
    RankGroupedMetric,
    RankGroupedMetricParams,
    RankGroup,
    StepTransition,
)
from mmarl.framework.core.env.interface_base import MMARLEnvInterfaceBase


@dataclass
class DummyParams(BaseMetricParams):
    pass


class DummyMetric(BaseMetric):
    def after_step(self, transition: StepTransition):
        return 1.5

    def on_episode_end(self, episode_stats):
        return None


class DummyRankMetric(RankGroupedMetric):
    def after_step(self, transition: StepTransition):
        return 1.0

    def on_episode_end(self, episode_stats):
        return None


def test_base_metric_step_and_reset():
    metric = DummyMetric(params=DummyParams(), name="m")

    class DummyEnv:
        env_rank = 0

    transition = StepTransition(
        observations=[],
        share_observations=[],
        rewards=[],
        dones=[],
        infos=[],
        action_available=None,
        env=cast(MMARLEnvInterfaceBase, DummyEnv()),
    )

    metric.step(transition)
    metric.step(transition)

    assert metric.get_raw_data() == [1.5, 1.5]

    metric.preserve_on_reset = False
    metric.reset()
    assert metric.get_raw_data() == []


def test_rank_grouped_metric_duplicate_rank_raises():
    params = RankGroupedMetricParams(
        groups=[
            RankGroup(name="g1", ranks=[0, 1]),
            RankGroup(name="g2", ranks=[1, 2]),
        ]
    )

    with pytest.raises(ValueError):
        DummyRankMetric(params=params)
