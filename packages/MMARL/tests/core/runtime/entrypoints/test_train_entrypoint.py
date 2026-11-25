"""BaseTrainEntrypoint 行为测试"""

from dataclasses import dataclass

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, BaseEnvConfig, BaseAlgoConfig, CheckpointConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId


class DummyRunner:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.run_called = False

    def run(self):
        self.run_called = True


@dataclass
class DummyEnvConfig(BaseEnvConfig):
    env_id: EnvId = EnvId.PETTINGZOO_MW
    max_cycles: int = 2


@dataclass
class DummyAlgoConfig(BaseAlgoConfig):
    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]


class DummyTrainEntrypoint(BaseTrainEntrypoint):
    pass


def test_build_runner_sets_model_dir(tmp_path):
    AlgoId.MAPPO._runner_cls = DummyRunner  # type: ignore[attr-defined]

    env_cfg = DummyEnvConfig()
    algo_cfg = DummyAlgoConfig()

    exp = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=env_cfg,
        algo_id=AlgoId.MAPPO,
        algo_cfg=algo_cfg,
    )

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()

    entry = DummyTrainEntrypoint(exp, checkpoint=CheckpointConfig(path=str(ckpt_dir)))
    runner = entry._build_runner("train", "exp")

    model_dir = runner.kwargs["algo_args"]["train"]["model_dir"]
    assert model_dir == str(ckpt_dir)
