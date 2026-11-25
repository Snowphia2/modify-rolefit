"""Debug 插件测试"""

import numpy as np

import mmarl.framework.core.runtime.plugins.optional.debug  # noqa: F401

from mmarl.framework.core.runtime.plugins.optional.debug.base_handler import BaseDebugHandler
from mmarl.framework.core.runtime.plugins.optional.debug.context import DebugStepContext


class DummyHandler(BaseDebugHandler):
    def on_step(self, ctx: DebugStepContext) -> None:
        return None


def test_debug_handler_extractors():
    handler = DummyHandler()

    class DummyEnv:
        def __init__(self):
            self.root_env = "root"

    ctx = DebugStepContext(
        env=DummyEnv(),
        step_idx=1,
        episode_idx=0,
        observations=np.zeros((1, 4)),
        rewards=np.array([1.0]),
        dones=np.array([False]),
        actions=np.array([0.0]),
        infos=[{"k": 7}],
    )

    assert handler.get_obs(ctx, agent_idx=0).shape == (4,)
    assert handler.get_obs_slice(ctx, 1, 3, agent_idx=0).shape == (2,)
    assert handler.get_info(ctx, "k", agent_idx=0) == 7
    assert handler.get_all_infos(ctx) == [{"k": 7}]
    assert handler.get_root_env(ctx) == "root"

    summary = handler.get_step_summary(ctx)
    assert summary["step_idx"] == 1
    assert summary["episode_idx"] == 0
