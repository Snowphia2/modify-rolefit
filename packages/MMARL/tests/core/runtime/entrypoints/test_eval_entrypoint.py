"""BaseEvalEntrypoint 行为测试"""

from dataclasses import dataclass

from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, BaseEnvConfig, BaseAlgoConfig, CheckpointConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId


class DummyEvalEnvs:
    def __init__(self):
        self.eval_once_enabled = False

    def set_eval_once_mode(self, enabled: bool):
        self.eval_once_enabled = enabled


class OnPolicyDummyRunner:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.eval_envs = DummyEvalEnvs()

    def eval(self):
        return None

    def close(self):
        return None


@dataclass
class DummyEnvConfig(BaseEnvConfig):
    env_id: EnvId = EnvId.PETTINGZOO_MW
    max_cycles: int = 2


@dataclass
class DummyAlgoConfig(BaseAlgoConfig):
    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]


class DummyEvalEntrypoint(BaseEvalEntrypoint):
    pass


def test_build_runner_with_checkpoint_sets_model_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(AlgoId.MAPPO, '_runner_cls', OnPolicyDummyRunner, raising=False)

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

    def _create_runner_stub(_runner_cls, harl_cfg):
        return OnPolicyDummyRunner(**harl_cfg)

    monkeypatch.setattr(
        DummyEvalEntrypoint,
        "create_runner",
        staticmethod(_create_runner_stub),
    )

    entry = DummyEvalEntrypoint(exp, CheckpointConfig(path=str(ckpt_dir)), is_eval_once=True)
    entry._build_runner_with_checkpoint("eval", "exp", str(ckpt_dir))

    runner = entry._runner
    assert isinstance(runner, OnPolicyDummyRunner)
    model_dir = runner.kwargs["algo_args"]["train"]["model_dir"]
    assert model_dir == str(ckpt_dir)
    assert runner.eval_envs.eval_once_enabled is True
