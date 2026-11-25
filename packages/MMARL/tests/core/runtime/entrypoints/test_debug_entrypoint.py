"""BaseDebugEntrypoint 分支选择测试"""

from dataclasses import dataclass

from mmarl.framework.core.runtime.entrypoints.debug import BaseDebugEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, BaseEnvConfig, BaseAlgoConfig, CheckpointConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId
from mmarl.framework.core.runtime.plugins.optional.debug import BaseDebugHandler


class DummyHandler(BaseDebugHandler):
    def on_step(self, ctx):
        return None


class DummyRunner:
    def __init__(self):
        self.eval_envs = object()
        self.manual_expand_dims = False
        self.algo_args = {"eval": {"n_eval_episodes": 1}}
        self.env_num = 1
        self.num_agents = 1
        self.recurrent_n = 1
        self.rnn_hidden_size = 1
        self.actor = []

    def close(self):
        return None


@dataclass
class DummyEnvConfig(BaseEnvConfig):
    env_id: EnvId = EnvId.PETTINGZOO_MW
    max_cycles: int = 2


@dataclass
class DummyAlgoConfig(BaseAlgoConfig):
    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]


class DummyDebugEntrypoint(BaseDebugEntrypoint):
    def __init__(self, experiment, checkpoint, handler):
        super().__init__(experiment, checkpoint, handler)
        self.manual_called = False
        self.normal_called = False

    def _debug_loop_manual_expand_dims(self, eval_envs, n_episodes):
        self.manual_called = True

    def _debug_loop_normal(self, eval_envs, n_episodes):
        self.normal_called = True


def test_debug_loop_selects_branch():
    exp = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=DummyEnvConfig(),
        algo_id=AlgoId.MAPPO,
        algo_cfg=DummyAlgoConfig(),
    )

    entry = DummyDebugEntrypoint(exp, CheckpointConfig(path="/tmp"), DummyHandler())
    entry._runner = DummyRunner()

    entry._debug_loop()
    assert entry.normal_called is True

    entry._runner.manual_expand_dims = True
    entry.manual_called = False
    entry.normal_called = False

    entry._debug_loop()
    assert entry.manual_called is True
