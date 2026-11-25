"""SummarySpec 构建测试"""

from dataclasses import dataclass

import mmarl.framework.core.env.plugins.optional.summaries  # noqa: F401
from mmarl.framework.core.env.plugins.optional.summaries.base_summary import (
    BaseSummary,
    BaseSummaryParams,
    SummarySpec,
)
from mmarl.framework.core.env.plugins.core.overrides import override


@dataclass
class DummyParams(BaseSummaryParams):
    value: int = 1


class DummySummary(BaseSummary):
    def generate(self, logger, ctx):
        if isinstance(self.params, DummyParams):
            return f"v={self.params.value}"
        return "v=0"


class OverrideSummary(DummySummary):
    pass


def test_summary_spec_build_with_override():
    registry = override._registry
    registry._candidates = {}
    registry._active = {}

    @override.override_candidate(DummySummary)
    class Candidate(OverrideSummary):
        pass

    cfg = override.OverrideConfig

    class LocalConfig(cfg):
        def configure(self):
            self.register(DummySummary, Candidate)

    LocalConfig().configure()

    spec = SummarySpec(name="s", impl_cls=DummySummary, params=DummyParams(value=7))
    summary = spec.build()

    assert isinstance(summary, Candidate)
    assert summary.generate(None, {}) == "v=7"
