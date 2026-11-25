"""checkpoint_resolver 行为测试"""

from pathlib import Path
import pytest

from mmarl.framework.core.runtime.plugins.core.checkpoint_resolver.checkpoint_resolver import (
    resolve_checkpoint_from_run,
    _find_local_checkpoint,
)


def test_resolve_checkpoint_invalid_format(tmp_path: Path):
    with pytest.raises(ValueError):
        resolve_checkpoint_from_run("bad-format", tmp_path)


def test_find_local_checkpoint_single_match(tmp_path: Path):
    results = tmp_path / "results"
    models_dir = results / "260101" / "1200" / "01-001-env" / "train" / "result" / "models"
    models_dir.mkdir(parents=True)

    found = _find_local_checkpoint(results, "0101", "1200", "01", "001")
    assert found == models_dir


def test_find_local_checkpoint_multiple_match_raises(tmp_path: Path):
    results = tmp_path / "results"
    (results / "260101" / "1200" / "01-001-env" / "train" / "result" / "models").mkdir(parents=True)
    (results / "260101" / "1200" / "01-001-env2" / "train" / "result" / "models").mkdir(parents=True)

    with pytest.raises(ValueError):
        _find_local_checkpoint(results, "0101", "1200", "01", "001")
