"""GroupedMetricAdapter 分组逻辑测试"""

from dataclasses import dataclass
from typing import cast

from mmarl.framework.core.env.plugins.core.metrics.grouped_adapter import GroupedMetricAdapter
from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
    BaseMetric,
    BaseMetricParams,
    RankGroupedMetricParams,
    RankGroup,
    StepTransition,
)
from mmarl.framework.core.env.interface_base import MMARLEnvInterfaceBase


@dataclass
class DummyParams(BaseMetricParams):
    pass


class StepMetric(BaseMetric):
    def after_step(self, transition: StepTransition):
        return float(transition.env.env_rank)

    def on_episode_end(self, episode_stats):
        return None


class EpisodeMetric(BaseMetric):
    def after_step(self, transition: StepTransition):
        return None

    def on_episode_end(self, episode_stats):
        self._data.append(42.0)


class DummyEnv:
    def __init__(self, env_rank: int):
        self.env_rank = env_rank


def _transition(env_rank: int) -> StepTransition:
    return StepTransition(
        observations=[],
        share_observations=[],
        rewards=[],
        dones=[],
        infos=[],
        action_available=None,
        env=cast(MMARLEnvInterfaceBase, DummyEnv(env_rank)),
    )


def test_grouped_adapter_step_level():
    params = RankGroupedMetricParams(
        groups=[RankGroup(name="g0", ranks=[0]), RankGroup(name="g1", ranks=[1])],
        include_overall=True,
    )

    adapter = GroupedMetricAdapter(inner_metric=StepMetric(), grouped_params=params, name="m")

    adapter.step(_transition(0))
    adapter.step(_transition(1))

    assert adapter.get_group_raw_data("g0") == [0.0]
    assert adapter.get_group_raw_data("g1") == [1.0]
    assert adapter.get_raw_data() == [0.0, 1.0]


def test_grouped_adapter_episode_level():
    params = RankGroupedMetricParams(
        groups=[RankGroup(name="g0", ranks=[0])],
        include_overall=True,
    )

    adapter = GroupedMetricAdapter(inner_metric=EpisodeMetric(), grouped_params=params, name="m")
    adapter.step(_transition(0))
    adapter.on_episode_end({})

    assert adapter.get_group_raw_data("g0") == [42.0]
    assert adapter.get_raw_data() == [42.0]
