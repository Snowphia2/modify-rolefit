"""BaseCustomizedEnv 运行流程测试"""

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core.configs.configs import BaseEnvConfig, BaseAlgoConfig, WandbConfig, CheckpointConfig, RunGroupConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId


# ════════════════════════════════════════════════════════
# Dummy Config
# ════════════════════════════════════════════════════════


@dataclass
class DummyEnvConfig(BaseEnvConfig):
    env_id: EnvId = EnvId.PETTINGZOO_MW
    max_cycles: int = 2


@dataclass
class DummyAlgoConfig(BaseAlgoConfig):
    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]


@dataclass
class DummyRunConfig(HydraRunConfig):
    env_cfg: DummyEnvConfig = field(default_factory=DummyEnvConfig)
    train_algo_cfg: DummyAlgoConfig = field(default_factory=DummyAlgoConfig)
    eval_algo_cfg: DummyAlgoConfig = field(default_factory=DummyAlgoConfig)
    wandb: WandbConfig = field(default_factory=lambda: WandbConfig(enabled=False))
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    run_group: RunGroupConfig = field(default_factory=RunGroupConfig)


# ════════════════════════════════════════════════════════
# Dummy Entrypoints
# ════════════════════════════════════════════════════════


class DummyEntrypoint:
    last_instance: "DummyEntrypoint | None" = None

    def __init__(self, experiment, *args, **kwargs):
        self.experiment = experiment
        self.args = args
        self.kwargs = kwargs
        self.ran = False
        self._run_group: str | None = None
        self._new_arch_results_dir: Path | None = None
        self._new_arch_logs_dir: Path | None = None
        DummyEntrypoint.last_instance = self

    def run(self, *args, **kwargs):
        self.ran = True


class DummyEvalEntrypoint(DummyEntrypoint):
    pass


class DummyEvalOnceEntrypoint(DummyEntrypoint):
    def __init__(self, experiment, checkpoint, is_eval_once: bool = False):
        super().__init__(experiment, checkpoint, is_eval_once=is_eval_once)


class DummyCustomizedEnv(BaseCustomizedEnv):
    default_config_cls = DummyRunConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        return EntrypointBundle(
            train=DummyEntrypoint,
            eval=DummyEvalEntrypoint,
            render=DummyEntrypoint,
            eval_once=None,
            eval_every=None,
            debug=None,
            debug_session=None,
        )


class DummyCustomizedEnvWithEvalOnce(BaseCustomizedEnv):
    default_config_cls = DummyRunConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        return EntrypointBundle(
            train=DummyEntrypoint,
            eval=DummyEvalEntrypoint,
            render=DummyEntrypoint,
            eval_once=DummyEvalOnceEntrypoint,
        )


# ════════════════════════════════════════════════════════
# 测试用例
# ════════════════════════════════════════════════════════


def test_infer_directories_from_config_path(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "new_arch" / "runs" / "260101" / "exp" / "config.py"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("# config", encoding="utf-8")

    monkeypatch.setattr(DummyCustomizedEnv, "_infer_config_file_path", lambda: config_path)
    results_dir, logs_dir = DummyCustomizedEnv._infer_directories()

    assert results_dir == tmp_path / "new_arch" / "results"
    assert logs_dir == config_path.parent / "logs"


def test_run_uses_manual_run_group(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "new_arch" / "runs" / "260101" / "exp" / "config.py"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("# config", encoding="utf-8")

    monkeypatch.setattr(DummyCustomizedEnv, "_infer_config_file_path", lambda: config_path)
    monkeypatch.setattr(DummyCustomizedEnv, "_infer_directories", lambda: (tmp_path / "results", tmp_path / "logs"))

    # 避免真实快照复制
    from mmarl.framework.core.runtime.plugins.core.snapshot.snapshot import SnapshotManager

    monkeypatch.setattr(SnapshotManager, "create_snapshots", lambda self: None)

    cfg = DummyRunConfig(mode=RunMode.TRAIN)
    cfg.run_group.manual_path = "manual/path"

    DummyCustomizedEnv.run(cfg)

    instance = DummyEntrypoint.last_instance
    assert instance is not None
    assert instance._run_group == "manual/path"
    assert instance.ran is True


def test_eval_once_entrypoint_preferred(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "new_arch" / "runs" / "260101" / "exp" / "config.py"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("# config", encoding="utf-8")

    monkeypatch.setattr(DummyCustomizedEnvWithEvalOnce, "_infer_config_file_path", lambda: config_path)
    monkeypatch.setattr(DummyCustomizedEnvWithEvalOnce, "_infer_directories", lambda: (tmp_path / "results", tmp_path / "logs"))

    from mmarl.framework.core.runtime.plugins.core.snapshot.snapshot import SnapshotManager
    monkeypatch.setattr(SnapshotManager, "create_snapshots", lambda self: None)

    cfg = DummyRunConfig(mode=RunMode.EVAL_ONCE)
    cfg.checkpoint = CheckpointConfig(path=str(tmp_path))

    DummyCustomizedEnvWithEvalOnce.run(cfg)

    instance = DummyEntrypoint.last_instance
    assert instance is not None
    assert isinstance(instance, DummyEvalOnceEntrypoint)
    assert instance.args[0] == cfg.checkpoint


def test_debug_mode_requires_handler(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "new_arch" / "runs" / "260101" / "exp" / "config.py"
    config_path.parent.mkdir(parents=True)
    config_path.write_text("# config", encoding="utf-8")

    monkeypatch.setattr(DummyCustomizedEnv, "_infer_config_file_path", lambda: config_path)
    monkeypatch.setattr(DummyCustomizedEnv, "_infer_directories", lambda: (tmp_path / "results", tmp_path / "logs"))

    from mmarl.framework.core.runtime.plugins.core.snapshot.snapshot import SnapshotManager
    monkeypatch.setattr(SnapshotManager, "create_snapshots", lambda self: None)

    cfg = DummyRunConfig(mode=RunMode.DEBUG)
    cfg.checkpoint = CheckpointConfig(path=str(tmp_path))

    with pytest.raises(ValueError):
        DummyCustomizedEnv.run(cfg)
