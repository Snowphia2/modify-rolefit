"""MMARLEnvInterfaceWithPluginsBase Hook 顺序测试"""

from dataclasses import dataclass
from typing import cast
import numpy as np
import gymnasium as gym

from mmarl.framework.core.env.interface_base import MMARLEnvInterfaceBase, GeneralActionType
from mmarl.framework.core.env.interface_with_plugins_base import (
    MMARLEnvInterfaceWithPluginsBase,
)
from mmarl.framework.core.env.plugins.core.events import EventSpec, EVENT_REGISTRY
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec, PLAYBOOK_REGISTRY
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec, METRIC_REGISTRY
from mmarl.framework.core.env.plugins.core.events.base_event import BaseEvent, BaseEventParams
from mmarl.framework.core.env.plugins.core.playbooks.base_playbook import BasePlaybook, BasePlaybookParams
from mmarl.framework.core.env.plugins.core.metrics.base_metric import BaseMetric, BaseMetricParams, StepTransition


# ════════════════════════════════════════════════════════
# Dummy 组件
# ════════════════════════════════════════════════════════


@dataclass
class DummyEventParams(BaseEventParams):
    pass


class DummyEvent(BaseEvent):
    def __init__(self, params=None):
        super().__init__(params)
        self.calls: list[str] = []

    def on_reset(self, env, ctx):
        self.calls.append("event_reset")

    def before_step(self, env, actions, ctx):
        self.calls.append("event_before")

    def after_step(self, env, transition, ctx):
        self.calls.append("event_after")


@dataclass
class DummyPlaybookParams(BasePlaybookParams):
    pass


class DummyPlaybook(BasePlaybook):
    def get_events(self):
        return [EventSpec(name="dummy", impl_id="dummy_event")]

    def on_reset(self, env, ctx):
        env._call_order.append("playbook_reset")

    def before_step(self, env, actions, ctx):
        env._call_order.append("playbook_before")

    def after_step(self, env, transition, ctx):
        env._call_order.append("playbook_after")


@dataclass
class DummyMetricParams(BaseMetricParams):
    pass


class DummyMetric(BaseMetric):
    def __init__(self, params=None):
        super().__init__(params=params, name="dummy_metric")
        self.step_count = 0
        self.episode_count = 0

    def after_step(self, transition: StepTransition):
        self.step_count += 1
        return 1.0

    def on_episode_end(self, episode_stats):
        self.episode_count += 1


# ════════════════════════════════════════════════════════
# Dummy Env
# ════════════════════════════════════════════════════════


class DummyEnvInterface(MMARLEnvInterfaceBase):
    def __init__(self):
        self.discrete = True
        self.max_cycles = 2
        self.library_env = object()
        self.root_env = object()
        super().__init__()

    def step(self, actions: list[GeneralActionType]):
        self.cur_step += 1
        obs = [np.zeros(1, dtype=np.float32) for _ in self.agents]
        share_obs = [np.zeros(1, dtype=np.float32) for _ in self.agents]
        rewards = [[0.0] for _ in self.agents]
        dones = [self.cur_step >= 1 for _ in self.agents]
        infos = [{"step": self.cur_step} for _ in self.agents]
        return obs, share_obs, rewards, dones, infos, self.get_avail_actions()

    def reset(self):
        self.cur_step = 0
        obs = [np.zeros(1, dtype=np.float32) for _ in self.agents]
        share_obs = [np.zeros(1, dtype=np.float32) for _ in self.agents]
        return obs, share_obs, self.get_avail_actions()

    def close(self):
        return None

    def render(self):
        return None

    def seed(self, seed: int):
        return None

    def get_num_agents(self):
        return 2

    def get_agents(self):
        return ["agent_0", "agent_1"]

    def get_single_observation_space(self, agent):
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def get_single_action_space(self, agent):
        return gym.spaces.Discrete(2)

    def get_single_share_observation_space(self):
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)


class DummyMMARLEnv(MMARLEnvInterfaceWithPluginsBase, DummyEnvInterface):
    def __init__(self, playbook_specs, metric_cfgs):
        self._call_order: list[str] = []
        MMARLEnvInterfaceWithPluginsBase.__init__(self, playbook_specs, metric_cfgs)
        DummyEnvInterface.__init__(self)


# ════════════════════════════════════════════════════════
# 测试用例
# ════════════════════════════════════════════════════════


def test_hook_order_and_eval_once_mode():
    EVENT_REGISTRY["dummy_event"] = DummyEvent
    PLAYBOOK_REGISTRY["dummy_playbook"] = DummyPlaybook
    METRIC_REGISTRY["dummy_metric"] = DummyMetric

    playbook_specs = [PlaybookSpec(name="pb", impl_id="dummy_playbook")]
    metric_specs = [MetricSpec(name="m1", impl_id="dummy_metric")]

    env = DummyMMARLEnv(playbook_specs, metric_specs)
    env.set_eval_once_mode(True)

    # reset
    env.reset()

    # step 1（触发 episode end）
    env.step([np.array([0]), np.array([0])])

    # step 2（eval_once 后不再采集 metric）
    env.step([np.array([0]), np.array([0])])

    metric = cast(DummyMetric, env._metrics[0])

    assert metric.step_count == 1
    assert metric.episode_count == 1

    # Playbook 顺序验证
    assert env._call_order == [
        "playbook_reset",
        "playbook_before",
        "playbook_after",
        "playbook_before",
        "playbook_after",
    ]

    # Event 顺序验证
    event = cast(DummyEvent, env._events[0])
    assert event.calls == [
        "event_reset",
        "event_before",
        "event_after",
        "event_before",
        "event_after",
    ]

    # 清理注册表
    EVENT_REGISTRY.pop("dummy_event")
    PLAYBOOK_REGISTRY.pop("dummy_playbook")
    METRIC_REGISTRY.pop("dummy_metric")
