"""配置基础正确性测试"""

from dataclasses import dataclass
from pathlib import Path
import os
import time

import pytest

from mmarl.framework.core.configs.configs import (
    BaseEnvConfig,
    BaseAlgoConfig,
    ExperimentConfig,
    CheckpointConfig,
)
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId


# ════════════════════════════════════════════════════════
# 测试配置定义
# ════════════════════════════════════════════════════════


@dataclass
class DummyEnvConfig(BaseEnvConfig):
    """最小环境配置"""

    env_id: EnvId = EnvId.PETTINGZOO_MW
    max_cycles: int = 5


@dataclass
class DummyAlgoConfig(BaseAlgoConfig):
    """最小算法配置"""

    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]


# ════════════════════════════════════════════════════════
# BaseEnvConfig
# ════════════════════════════════════════════════════════


def test_base_env_get_episode_length_uses_max_cycles():
    cfg = DummyEnvConfig(max_cycles=7)
    assert cfg.get_episode_length() == 7


def test_base_env_get_episode_length_requires_max_cycles():
    @dataclass
    class NoCyclesEnvConfig(BaseEnvConfig):
        env_id: EnvId = EnvId.PETTINGZOO_MW

    with pytest.raises(NotImplementedError):
        NoCyclesEnvConfig().get_episode_length()


def test_base_env_to_harl_env_args_asdict():
    cfg = DummyEnvConfig(max_cycles=3)
    env_args = cfg.to_harl_env_args()
    assert env_args["max_cycles"] == 3
    assert env_args["env_id"] == EnvId.PETTINGZOO_MW


# ════════════════════════════════════════════════════════
# ExperimentConfig
# ════════════════════════════════════════════════════════


def test_experiment_config_fields():
    env_cfg = DummyEnvConfig()
    algo_cfg = DummyAlgoConfig()

    exp = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=env_cfg,
        algo_id=AlgoId.MAPPO,
        algo_cfg=algo_cfg,
        wandb=None,
    )

    assert exp.env_id == EnvId.PETTINGZOO_MW
    assert exp.env_cfg is env_cfg
    assert exp.algo_id == AlgoId.MAPPO
    assert exp.algo_cfg is algo_cfg


# ════════════════════════════════════════════════════════
# CheckpointConfig
# ════════════════════════════════════════════════════════


def test_checkpoint_resolve_path_priority_path(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir(parents=True)

    cfg = CheckpointConfig(path=str(ckpt_dir))
    resolved = cfg.resolve_path(tmp_path / "exp")

    assert resolved == ckpt_dir


def test_checkpoint_resolve_path_relative(tmp_path: Path):
    cfg = CheckpointConfig(relative_path="foo/bar")
    resolved = cfg.resolve_path(tmp_path / "exp")
    assert resolved == (tmp_path / "exp" / "results" / "foo/bar")


def test_checkpoint_resolve_path_from_experiment_selects_latest(tmp_path: Path):
    # 构造目录结构
    experiments_dir = tmp_path / "experiments"
    current_exp = experiments_dir / "current_exp"
    target_exp = experiments_dir / "target_exp"

    results_dir = target_exp / "results"
    older = results_dir / "260101" / "1200" / "01-001-env" / "train" / "models"
    newer = results_dir / "260101" / "1201" / "02-002-env" / "train" / "models"

    older.mkdir(parents=True, exist_ok=True)
    newer.mkdir(parents=True, exist_ok=True)

    # 修改 mtime，确保 newer 更新
    older_time = time.time() - 100
    newer_time = time.time()
    os.utime(older, (older_time, older_time))
    os.utime(newer, (newer_time, newer_time))

    cfg = CheckpointConfig(from_experiment="target_exp")
    resolved = cfg.resolve_path(current_exp)

    assert resolved == newer


def test_checkpoint_resolve_path_requires_one(tmp_path: Path):
    cfg = CheckpointConfig()
    with pytest.raises(ValueError):
        cfg.resolve_path(tmp_path / "exp")
