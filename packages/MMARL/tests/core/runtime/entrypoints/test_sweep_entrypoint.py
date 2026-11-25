"""BaseSweepEntrypoint 流程测试"""

from pathlib import Path

import pytest

from mmarl.framework.core.runtime.entrypoints.sweep import BaseSweepEntrypoint
from mmarl.framework.core.configs.configs import SweepConfig


def test_resolve_yaml_path_relative(tmp_path: Path):
    yaml_path = tmp_path / "sweep.yaml"
    yaml_path.write_text("name: test", encoding="utf-8")

    cfg = SweepConfig(yaml_path="sweep.yaml")
    entry = BaseSweepEntrypoint(cfg, config_file_path=tmp_path / "config.py")

    resolved = entry._resolve_yaml_path()
    assert resolved == yaml_path.resolve()


def test_resolve_yaml_path_missing_raises(tmp_path: Path):
    cfg = SweepConfig(yaml_path=None)
    entry = BaseSweepEntrypoint(cfg, config_file_path=tmp_path / "config.py")

    with pytest.raises(ValueError):
        entry._resolve_yaml_path()


def test_init_sweep_parses_sweep_id(monkeypatch, tmp_path: Path):
    yaml_path = tmp_path / "sweep.yaml"
    yaml_path.write_text("name: test", encoding="utf-8")

    cfg = SweepConfig(yaml_path=str(yaml_path))
    entry = BaseSweepEntrypoint(cfg, config_file_path=tmp_path / "config.py")

    class DummyResult:
        returncode = 0
        stdout = "Created sweep with ID: entity/project/abc123"
        stderr = ""

    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: DummyResult())

    sweep_id = entry._init_sweep(yaml_path)
    assert sweep_id == "entity/project/abc123"
