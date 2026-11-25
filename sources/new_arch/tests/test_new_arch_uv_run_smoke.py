"""new_arch uv run -m 冒烟测试"""

from __future__ import annotations

from pathlib import Path
import subprocess
import shutil

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _collect_config_snapshots(results_base: Path, mode: str) -> set[Path]:
    return set(results_base.glob(f"**/{mode}/config_snapshot.py"))


def _collect_log_symlinks(logs_base: Path) -> set[Path]:
    return {p for p in logs_base.glob("**/results") if p.is_symlink()}


def _run_uv_module(module: str) -> None:
    if shutil.which("uv") is None:
        pytest.skip("uv 不可用，跳过 new_arch uv run 流程测试")

    subprocess.run(
        ["uv", "run", "-m", module],
        cwd=_repo_root(),
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.integration
def test_uv_run_train_creates_snapshot_and_symlink():
    repo_root = _repo_root()
    results_base = repo_root / "sources" / "new_arch" / "results"
    logs_base = repo_root / "sources" / "new_arch" / "runs" / "260203" / "ci_smoke" / "logs"

    before_snapshots = _collect_config_snapshots(results_base, "train")
    before_symlinks = _collect_log_symlinks(logs_base)

    _run_uv_module("sources.new_arch.runs.260203.ci_smoke.config")

    after_snapshots = _collect_config_snapshots(results_base, "train")
    after_symlinks = _collect_log_symlinks(logs_base)

    new_snapshots = after_snapshots - before_snapshots
    assert new_snapshots, "未生成新的 config_snapshot.py"

    snapshot = sorted(new_snapshots, key=lambda p: p.stat().st_mtime)[-1]
    snapshot_dir = snapshot.parent / "customized_env_snapshot"

    assert snapshot_dir.exists()

    new_symlinks = after_symlinks - before_symlinks
    assert new_symlinks, "未生成 logs/results 软链接"


@pytest.mark.integration
def test_uv_run_eval_creates_snapshot_and_symlink():
    repo_root = _repo_root()
    results_base = repo_root / "sources" / "new_arch" / "results"
    logs_base = repo_root / "sources" / "new_arch" / "eval_runs" / "260203" / "ci_smoke_eval" / "logs"

    before_snapshots = _collect_config_snapshots(results_base, "eval")
    before_symlinks = _collect_log_symlinks(logs_base)

    _run_uv_module("sources.new_arch.eval_runs.260203.ci_smoke_eval.config")

    after_snapshots = _collect_config_snapshots(results_base, "eval")
    after_symlinks = _collect_log_symlinks(logs_base)

    new_snapshots = after_snapshots - before_snapshots
    assert new_snapshots, "未生成新的 eval config_snapshot.py"

    snapshot = sorted(new_snapshots, key=lambda p: p.stat().st_mtime)[-1]
    snapshot_dir = snapshot.parent / "customized_env_snapshot"

    assert snapshot_dir.exists()

    new_symlinks = after_symlinks - before_symlinks
    assert new_symlinks, "未生成 eval logs/results 软链接"
