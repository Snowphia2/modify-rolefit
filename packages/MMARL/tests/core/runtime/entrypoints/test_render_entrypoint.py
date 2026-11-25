"""BaseRenderEntrypoint 渲染流程测试"""

from dataclasses import dataclass

from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
from mmarl.framework.core.configs.configs import (
    ExperimentConfig,
    BaseEnvConfig,
    BaseAlgoConfig,
    CheckpointConfig,
)
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId
from mmarl.framework.core.runtime.plugins.optional.render.base_render_collector import (
    BaseRenderDataCollector,
    RenderStepContext,
)


class DummyRunner:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.collector = None

    def set_render_collector(self, collector):
        self.collector = collector

    def render(self, mode: str):
        extra = {}
        if self.collector is not None:
            extra = self.collector.get_results()
        return (["frame"], [0.0], extra)

    def close(self):
        return None


class DummyRunner2Tuple(DummyRunner):
    def render(self, mode: str):
        return (["frame2"], [2.0])


class DummyRunner4Tuple(DummyRunner):
    def render(self, mode: str):
        return (["frame4"], [4.0], [["obs"]], [["lidar"]])


@dataclass
class DummyEnvConfig(BaseEnvConfig):
    env_id: EnvId = EnvId.PETTINGZOO_MW
    max_cycles: int = 2


@dataclass
class DummyAlgoConfig(BaseAlgoConfig):
    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]


class DummyCollector(BaseRenderDataCollector):
    def on_step(self, ctx: RenderStepContext):
        return None

    def get_results(self):
        return {"extra": 1}


class DummyRenderEntrypoint(BaseRenderEntrypoint):
    def _create_render_collector(self):
        return DummyCollector()


def test_do_render_merges_extra_data():
    AlgoId.MAPPO._runner_cls = DummyRunner  # type: ignore[attr-defined]

    exp = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=DummyEnvConfig(),
        algo_id=AlgoId.MAPPO,
        algo_cfg=DummyAlgoConfig(),
    )

    entry = DummyRenderEntrypoint(exp, checkpoint=CheckpointConfig(path="/tmp"))
    entry._runner = DummyRunner()

    result = entry._do_render()
    assert result["rgb_array"] == ["frame"]
    assert result["rewards_arr"] == [0.0]
    assert result["extra"] == 1


def test_do_render_compatible_with_2_tuple():
    AlgoId.MAPPO._runner_cls = DummyRunner2Tuple  # type: ignore[attr-defined]

    exp = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=DummyEnvConfig(),
        algo_id=AlgoId.MAPPO,
        algo_cfg=DummyAlgoConfig(),
    )

    entry = DummyRenderEntrypoint(exp, checkpoint=CheckpointConfig(path="/tmp"))
    entry._runner = DummyRunner2Tuple()

    result = entry._do_render()
    assert result["rgb_array"] == ["frame2"]
    assert result["rewards_arr"] == [2.0]
    assert "extra" not in result


def test_do_render_compatible_with_4_tuple():
    AlgoId.MAPPO._runner_cls = DummyRunner4Tuple  # type: ignore[attr-defined]

    exp = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=DummyEnvConfig(),
        algo_id=AlgoId.MAPPO,
        algo_cfg=DummyAlgoConfig(),
    )

    entry = DummyRenderEntrypoint(exp, checkpoint=CheckpointConfig(path="/tmp"))
    entry._runner = DummyRunner4Tuple()

    result = entry._do_render()
    assert result["rgb_array"] == ["frame4"]
    assert result["rewards_arr"] == [4.0]
    assert result["episode_obses_arr"] == [["obs"]]
    assert result["lidar_obs_arr"] == [["lidar"]]
