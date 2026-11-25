"""Render 收集器测试"""

import mmarl.framework.core.runtime.plugins.optional.render  # noqa: F401
from mmarl.framework.core.runtime.plugins.optional.render.base_render_collector import (
    BaseRenderDataCollector,
    RenderStepContext,
)


class DummyCollector(BaseRenderDataCollector):
    def __init__(self):
        self.steps = 0

    def on_step(self, ctx: RenderStepContext):
        self.steps += 1

    def get_results(self):
        return {"steps": self.steps}


def test_render_collector_basic():
    collector = DummyCollector()

    ctx = RenderStepContext(
        env=None,
        observations=None,
        rewards=None,
        dones=None,
        infos=None,
        actions=None,
        episode_idx=0,
        step_idx=1,
    )

    collector.on_step(ctx)
    assert collector.get_results() == {"steps": 1}
