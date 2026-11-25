"""BaseInterfaceFactory 关键路径测试"""

from dataclasses import dataclass
from typing import cast
import numpy as np
import gymnasium as gym

from mmarl.framework.core.env.interface_factory import BaseInterfaceFactory
from mmarl.framework.core.env.interface_base import MMARLEnvInterfaceBase
from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase
from mmarl.framework.core.configs.configs import BaseEnvConfig
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec, PLAYBOOK_REGISTRY
from mmarl.framework.core.env.plugins.core.events import EventSpec, EVENT_REGISTRY
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec, METRIC_REGISTRY
from mmarl.framework.core.env.plugins.core.events.base_event import BaseEvent
from mmarl.framework.core.env.plugins.core.playbooks.base_playbook import BasePlaybook
from mmarl.framework.core.env.plugins.core.metrics.base_metric import BaseMetric


# ════════════════════════════════════════════════════════
# Dummy Env & Config
# ════════════════════════════════════════════════════════


@dataclass
class DummyEnvConfig(BaseEnvConfig):
    max_cycles: int = 3


class DummyBaseEnv(MMARLEnvInterfaceBase):
    def __init__(self, cfg: DummyEnvConfig):
        self.discrete = True
        self.max_cycles = cfg.max_cycles
        self.library_env = object()
        self.root_env = object()
        super().__init__()
        self.seed_value = None

    def step(self, actions):
        self.cur_step += 1
        obs = [np.zeros(1, dtype=np.float32) for _ in self.agents]
        share_obs = [np.zeros(1, dtype=np.float32) for _ in self.agents]
        rewards = [[0.0] for _ in self.agents]
        dones = [self.cur_step >= 1 for _ in self.agents]
        infos = [{} for _ in self.agents]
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
        self.seed_value = seed

    def get_num_agents(self):
        return 1

    def get_agents(self):
        return ["agent_0"]

    def get_single_observation_space(self, agent):
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

    def get_single_action_space(self, agent):
        return gym.spaces.Discrete(2)

    def get_single_share_observation_space(self):
        return gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)


class DummyMMARLEnv(MMARLEnvInterfaceWithPluginsBase, DummyBaseEnv):
    def __init__(self, cfg, playbook_specs=None, metric_cfgs=None):
        MMARLEnvInterfaceWithPluginsBase.__init__(self, playbook_specs, metric_cfgs)
        DummyBaseEnv.__init__(self, cfg)


class DummyFactory(BaseInterfaceFactory):
    def _get_base_interface_cls(self):
        return DummyBaseEnv

    def _get_mmarl_env_cls(self):
        return DummyMMARLEnv

    def _get_env_config_cls(self):
        return DummyEnvConfig


# ════════════════════════════════════════════════════════
# Dummy 组件
# ════════════════════════════════════════════════════════


class DummyEvent(BaseEvent):
    def on_reset(self, env, ctx):
        return None

    def before_step(self, env, actions, ctx):
        return None

    def after_step(self, env, transition, ctx):
        return None


class DummyPlaybook(BasePlaybook):
    def get_events(self):
        return [EventSpec(name="e", impl_id="dummy_event")]


class DummyMetric(BaseMetric):
    def after_step(self, transition):
        return None

    def on_episode_end(self, episode_stats):
        return None


# ════════════════════════════════════════════════════════
# 测试用例
# ════════════════════════════════════════════════════════


def test_extract_mmarl_args_variants():
    factory = DummyFactory()
    env_cfg = DummyEnvConfig(max_cycles=5)

    cfg, playbooks, metrics = factory._extract_mmarl_args({"_mmarl_env_cfg": env_cfg})
    assert cfg is env_cfg
    assert playbooks is None
    assert metrics is None

    cfg, _, _ = factory._extract_mmarl_args({"_mmarl_env_cfg": {"max_cycles": 7}})
    assert isinstance(cfg, DummyEnvConfig)
    assert cfg.max_cycles == 7

    cfg, _, _ = factory._extract_mmarl_args({"max_cycles": 9})
    assert cast(DummyEnvConfig, cfg).max_cycles == 9


def test_extract_mmarl_eval_args_fallback():
    factory = DummyFactory()
    cfg, _, _ = factory._extract_mmarl_eval_args({"max_cycles": 3})
    assert cast(DummyEnvConfig, cfg).max_cycles == 3


def test_create_env_instance_with_hooks():
    EVENT_REGISTRY["dummy_event"] = DummyEvent
    PLAYBOOK_REGISTRY["dummy_playbook"] = DummyPlaybook
    METRIC_REGISTRY["dummy_metric"] = DummyMetric

    factory = DummyFactory()
    cfg = DummyEnvConfig(max_cycles=2)

    playbook_specs = [PlaybookSpec(name="pb", impl_id="dummy_playbook")]
    metric_specs = [MetricSpec(name="m", impl_id="dummy_metric")]

    env = factory._create_env_instance(cfg, playbook_specs, metric_specs)
    assert isinstance(env, DummyMMARLEnv)

    EVENT_REGISTRY.pop("dummy_event")
    PLAYBOOK_REGISTRY.pop("dummy_playbook")
    METRIC_REGISTRY.pop("dummy_metric")


def test_make_single_env_with_rank_sets_seed_and_rank():
    factory = DummyFactory()
    cfg = DummyEnvConfig(max_cycles=2)

    env = factory.make_single_env_with_rank(
        seed=42,
        env_cfg=cfg,
        rank=3,
        is_eval=True,
        render_mode=False,
    )

    assert env.env_rank == 3
    assert env.is_eval is True
    assert cast(DummyBaseEnv, env).seed_value == 42 + 3 * 1000
