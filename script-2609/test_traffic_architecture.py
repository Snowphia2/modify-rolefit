"""分层回归：环境插件、延迟真值隔离、依赖快照和独立学习器装配。"""

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np

from mmarl.framework.core.configs.env_id import SumoInterfaceFactory
from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
from mmarl.framework.core.env.plugins.core.overrides.override import resolve_class
from mmarl.framework.envs.sumo.harl.sumo_interface import SumoEnvInterface
from mmarl.framework.core.runtime.plugins.core.snapshot.sources import capture_sources
from mmarl_custom.customized_envs.sumo_ingolstadt.dtde_entrypoint import DTDETrainEntrypoint
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21DTDEConfig, Ingolstadt21DTDEEnvConfig
from mmarl_custom.envs.sumo.compensation import CompensationRecorder, CompensationRuntime
from mmarl_custom.envs.sumo.telemetry import TrafficReading
from mmarl_custom.world_models.traffic_compensation import CompensationConfig, DelayedTelemetry, TrafficCompensator


def test_runtime_keeps_current_truth_out_of_controller(tmp_path: Path) -> None:
    class Source:
        def __init__(self):
            self.values = iter([TrafficReading(0, 9, 0, False), TrafficReading(100, 0, 0, False)])

        def read(self):
            return next(self.values)

    controller = TrafficCompensator(CompensationConfig(mode='persistence'))
    runtime = CompensationRuntime(Source(), controller, DelayedTelemetry(60),
                                  CompensationRecorder(tmp_path), 1, 0)
    original = np.asarray([1, 0])
    masks = [np.ones(4), np.ones(4)]
    runtime.before_step(original, masks)
    result = runtime.before_step(original, masks)
    np.testing.assert_array_equal(original, [1, 0])
    np.testing.assert_array_equal(result, [1, 2])
    assert list(controller.history) == [(0, 9)]
    runtime.close()
    events = [json.loads(line) for line in (tmp_path / 'compensation_decisions.jsonl').read_text().splitlines()]
    assert events[-1]['current_estimate'] == 9
    assert (tmp_path / 'compensation_truth.csv').read_text().splitlines()[-1] == '100,0.0,0,0'


def test_dependency_snapshot_includes_shared_implementation_and_hashes(tmp_path: Path) -> None:
    scene = tmp_path / 'scene.txt'
    scene.write_text('scene input')
    target = tmp_path / 'snapshot'
    capture_sources(target, ('mmarl_custom.envs.sumo', 'mmarl_custom.learning'), (scene,))
    assert (target / 'mmarl_custom/envs/sumo/interface.py').is_file()
    assert (target / 'mmarl_custom/learning/independent_ppo.py').is_file()
    for record in json.loads((target / 'manifest.json').read_text()):
        assert hashlib.sha256((target / record['snapshot']).read_bytes()).hexdigest() == record['sha256']


def test_scene_entrypoint_does_not_change_global_sumo_override() -> None:
    before = resolve_class(SumoEnvInterface)
    entry = DTDETrainEntrypoint(cast(Any, Ingolstadt21DTDEConfig()).to_experiment())
    try:
        assert resolve_class(SumoEnvInterface) is before
        assert Ingolstadt21DTDEEnvConfig().get_interface_class() is not before
    finally:
        entry._cleanup()


def test_public_environment_factory_runs_metrics_and_configured_reward() -> None:
    cfg = Ingolstadt21DTDEEnvConfig(num_seconds=20, reward_fn='average-speed',
                                   metric_cfgs=[MetricSpec(name='queue_length', impl_id='sumo.queue_length')])
    env = cast(Any, SumoInterfaceFactory().create_env(cfg))
    try:
        assert isinstance(env, MMARLEnvInterfaceWithPluginsBase)
        env.seed(9000)
        obs, state, available = env.reset()
        np.testing.assert_array_equal(obs, state)
        _, _, rewards, _, _, _ = env.step([np.asarray([0]) for _ in available])
        expected = [[env.root_env.traffic_signals[agent].last_reward] for agent in env.agents]
        np.testing.assert_allclose(rewards, expected)
        assert np.asarray(rewards).min() >= 0  # 不再被写死的负排队奖励覆盖。
        results = env.get_metrics_results()
        assert results
    finally:
        env.close()
