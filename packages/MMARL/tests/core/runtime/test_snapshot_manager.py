"""SnapshotManager 快照逻辑测试"""

from pathlib import Path

from mmarl.framework.core.runtime.plugins.core.snapshot.snapshot import SnapshotManager
from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv


class DummyCustomizedEnv(BaseCustomizedEnv):
    default_config_cls = None  # type: ignore[assignment]

    @classmethod
    def get_entrypoints(cls):
        raise NotImplementedError


def test_snapshot_manager_creates_files(tmp_path: Path):
    config_file = tmp_path / "config.py"
    config_file.write_text("# config", encoding="utf-8")

    results_dir = tmp_path / "results"
    logs_dir = tmp_path / "logs"

    manager = SnapshotManager(
        customized_env=DummyCustomizedEnv,
        config_file_path=config_file,
        results_dir=results_dir,
        logs_dir=logs_dir,
        mode="train",
        run_group="260101/1200/01-001-env",
    )

    manager.create_snapshots()

    assert manager.results_run_dir.exists()
    assert (manager.results_run_dir / "config_snapshot.py").exists()
    assert manager.snapshot_dir.exists()

    symlink_path = manager.logs_run_dir / "results"
    assert symlink_path.is_symlink()
    assert symlink_path.resolve() == manager.result_dir.resolve()
