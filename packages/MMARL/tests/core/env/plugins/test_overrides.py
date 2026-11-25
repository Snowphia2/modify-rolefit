"""Override 系统测试"""

from pathlib import Path
import textwrap

import pytest

from mmarl.framework.core.env.plugins.core.overrides import override


class Original:
    pass


class Other:
    pass


def test_override_candidate_and_register_active():
    registry = override._registry
    registry._candidates = {}
    registry._active = {}

    @override.override_candidate(Original)
    class MyOverride(Original):
        pass

    registry.register_active(Original, MyOverride)
    resolved = registry.resolve(Original)

    assert resolved is MyOverride


def test_override_register_mismatch_raises():
    registry = override._registry
    registry._candidates = {}
    registry._active = {}

    @override.override_candidate(Original)
    class MyOverride(Original):
        pass

    with pytest.raises(ValueError):
        registry.register_active(Other, MyOverride)


def test_load_overrides_executes_config(tmp_path: Path):
    registry = override._registry
    registry._candidates = {}
    registry._active = {}

    overrides_dir = tmp_path / "overrides"
    overrides_dir.mkdir(parents=True)

    (overrides_dir / "dummy_override.py").write_text(
        textwrap.dedent(
            """
            from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate

            class Original:
                pass

            @override_candidate(Original)
            class MyOverride(Original):
                pass
            """
        ),
        encoding="utf-8",
    )

    (overrides_dir / "__init__.py").write_text(
        textwrap.dedent(
            """
            from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
            from .dummy_override import Original, MyOverride

            class MyConfig(OverrideConfig):
                def configure(self):
                    self.register(Original, MyOverride)
            """
        ),
        encoding="utf-8",
    )

    override.load_overrides(overrides_dir)

    # 激活映射生效
    active = registry.get_active_overrides()
    assert len(active) == 1
    assert active[0][0].__name__ == "Original"
    assert active[0][1].__name__ == "MyOverride"
