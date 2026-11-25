"""HydraRunConfig 逻辑测试"""

from dataclasses import dataclass, field
from typing import cast
import pytest

from mmarl.framework.core.configs.hydra_config import (
    HydraRunConfig,
    RunConfigProtocol,
    RunMode,
)
from mmarl.framework.core.configs.configs import BaseEnvConfig, BaseAlgoConfig, WandbConfig
from mmarl.framework.core.configs.algo_id import AlgoId
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_configs import MultiAlgoEvalConfig, BaseMAPPOEvalConfig


# ════════════════════════════════════════════════════════
# 测试配置定义
# ════════════════════════════════════════════════════════


@dataclass
class DummyEnvConfig(BaseEnvConfig):
    env_id: EnvId = EnvId.PETTINGZOO_MW
    max_cycles: int = 4


@dataclass
class DummyAlgoConfig(BaseAlgoConfig):
    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]


@dataclass
class DummyEvalAlgoConfig(DummyAlgoConfig):
    pass


@dataclass
class DummyRunConfig(HydraRunConfig):
    env_cfg: DummyEnvConfig = field(default_factory=DummyEnvConfig)
    train_algo_cfg: DummyAlgoConfig = field(default_factory=DummyAlgoConfig)
    eval_algo_cfg: DummyEvalAlgoConfig = field(default_factory=DummyEvalAlgoConfig)
    wandb: WandbConfig = field(default_factory=lambda: WandbConfig(enabled=False))


# ════════════════════════════════════════════════════════
# 测试用例
# ════════════════════════════════════════════════════════


def test_to_experiment_train_mode_selects_train_cfg():
    cfg = DummyRunConfig(mode=RunMode.TRAIN)
    exp = cast(RunConfigProtocol, cfg).to_experiment()

    assert exp.env_id == EnvId.PETTINGZOO_MW
    assert exp.env_cfg is cfg.env_cfg
    assert exp.algo_cfg is cfg.train_algo_cfg
    assert exp.algo_id == AlgoId.MAPPO


def test_to_experiment_eval_mode_selects_eval_cfg():
    cfg = DummyRunConfig(mode=RunMode.EVAL)
    exp = cast(RunConfigProtocol, cfg).to_experiment()

    assert exp.env_cfg is cfg.env_cfg
    assert exp.algo_cfg is cfg.eval_algo_cfg
    assert exp.algo_id == AlgoId.MAPPO


def test_to_experiment_eval_mode_multi_algo():
    multi_eval = MultiAlgoEvalConfig(
        mappo=BaseMAPPOEvalConfig(),
    )
    cfg = DummyRunConfig(
        mode=RunMode.EVAL,
        algo_id=AlgoId.MAPPO,
        multi_algo_eval=multi_eval,
    )

    exp = cast(RunConfigProtocol, cfg).to_experiment()
    assert exp.algo_id == AlgoId.MAPPO
    assert exp.algo_cfg is multi_eval.mappo


def test_to_experiment_normalize_algo_id_string():
    cfg = DummyRunConfig(mode=RunMode.EVAL)
    cfg.algo_id = "MAPPO"  # type: ignore[assignment]

    exp = cast(RunConfigProtocol, cfg).to_experiment()
    assert exp.algo_id == AlgoId.MAPPO

    cfg.algo_id = "mappo"  # type: ignore[assignment]
    exp = cast(RunConfigProtocol, cfg).to_experiment()
    assert exp.algo_id == AlgoId.MAPPO


def test_to_experiment_invalid_algo_id_raises():
    cfg = DummyRunConfig(mode=RunMode.EVAL)
    cfg.algo_id = "NOT_EXIST"  # type: ignore[assignment]

    with pytest.raises(ValueError):
        cast(RunConfigProtocol, cfg).to_experiment()
