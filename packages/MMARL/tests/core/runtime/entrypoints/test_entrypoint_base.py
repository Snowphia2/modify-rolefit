"""BaseEntrypoint 关键逻辑测试"""

from dataclasses import dataclass, field

from mmarl.framework.core.runtime.entrypoints.base import BaseEntrypoint
from mmarl.framework.core.configs.configs import (
    ExperimentConfig,
    BaseEnvConfig,
    BaseAlgoConfig,
    WandbConfig,
)
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec, PLAYBOOK_REGISTRY
from mmarl.framework.core.env.plugins.core.events import EventSpec, EVENT_REGISTRY
from mmarl.framework.core.env.plugins.core.playbooks.base_playbook import BasePlaybook, BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events.base_event import BaseEvent
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec, METRIC_REGISTRY, WandbSummaryType
from mmarl.framework.core.env.plugins.core.metrics.base_metric import BaseMetric


# ════════════════════════════════════════════════════════
# Dummy 组件
# ════════════════════════════════════════════════════════


@dataclass
class DummyPlaybookParams(BasePlaybookParams):
    target_cycles: int = 3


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

    def apply_config_override(self, env_cfg):
        env_cfg.max_cycles = self.params.target_cycles  # type: ignore[assignment]
        return env_cfg


class DummyMetric(BaseMetric):
    wandb_summary = WandbSummaryType.MAX

    def after_step(self, transition):
        return None

    def on_episode_end(self, episode_stats):
        return None


# ════════════════════════════════════════════════════════
# Dummy Config
# ════════════════════════════════════════════════════════


@dataclass
class DummyEnvConfig(BaseEnvConfig):
    env_id: EnvId = EnvId.PETTINGZOO_MW
    max_cycles: int = 1
    playbook_specs: list[PlaybookSpec] = field(default_factory=list)
    eval_playbook_specs: list[PlaybookSpec] | None = None
    metric_cfgs: list[MetricSpec] = field(default_factory=list)


@dataclass
class DummyAlgoConfig(BaseAlgoConfig):
    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]


class DummyEntrypoint(BaseEntrypoint):
    pass


# ════════════════════════════════════════════════════════
# 测试用例
# ════════════════════════════════════════════════════════


def test_to_harl_config_applies_playbook_override():
    EVENT_REGISTRY["dummy_event"] = DummyEvent
    PLAYBOOK_REGISTRY["dummy_playbook"] = DummyPlaybook

    train_pb = PlaybookSpec(name="pb", impl_id="dummy_playbook", params=DummyPlaybookParams(target_cycles=7))
    eval_pb = PlaybookSpec(name="pb_eval", impl_id="dummy_playbook", params=DummyPlaybookParams(target_cycles=9))

    env_cfg = DummyEnvConfig(
        max_cycles=1,
        playbook_specs=[train_pb],
        eval_playbook_specs=[eval_pb],
    )

    exp = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=env_cfg,
        algo_id=AlgoId.MAPPO,
        algo_cfg=DummyAlgoConfig(),
        wandb=WandbConfig(enabled=False),
    )

    entry = DummyEntrypoint(exp)

    train_cfg = entry._to_harl_config("train", "exp")
    eval_cfg = entry._to_harl_config("eval", "exp")

    assert train_cfg["env_args"]["max_cycles"] == 7
    assert eval_cfg["env_args"]["max_cycles"] == 9

    EVENT_REGISTRY.pop("dummy_event")
    PLAYBOOK_REGISTRY.pop("dummy_playbook")


def test_collect_metric_definitions():
    METRIC_REGISTRY["dummy_metric"] = DummyMetric

    env_cfg = DummyEnvConfig(
        metric_cfgs=[MetricSpec(name="metric_a", impl_id="dummy_metric")]
    )

    exp = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=env_cfg,
        algo_id=AlgoId.MAPPO,
        algo_cfg=DummyAlgoConfig(),
        wandb=WandbConfig(enabled=True, metric_prefix="metric/"),
    )

    entry = DummyEntrypoint(exp)
    defs = entry._collect_metric_definitions()

    assert defs
    assert defs[0].name == "metric/metric_a"
    assert defs[0].summary == "max"

    METRIC_REGISTRY.pop("dummy_metric")


def test_get_default_exp_name_from_class_name():
    env_cfg = DummyEnvConfig()
    exp = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=env_cfg,
        algo_id=AlgoId.MAPPO,
        algo_cfg=DummyAlgoConfig(),
        wandb=None,
    )

    class ExampleEntrypoint(DummyEntrypoint):
        pass

    entry = ExampleEntrypoint(exp)
    assert entry.get_default_exp_name() == "example"
