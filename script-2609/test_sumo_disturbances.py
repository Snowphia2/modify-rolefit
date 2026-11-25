"""扰动生命周期与21路网真实Hook验证，不训练策略。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
from typing import Any, cast

import numpy as np
from omegaconf import OmegaConf
import pytest

from mmarl.framework.core.configs.env_id import SumoInterfaceFactory
from mmarl_custom.customized_envs.sumo_ingolstadt21.disturbances import Scenario, preset
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21DTDEEnvConfig
from mmarl_custom.envs.sumo.disturbances import (
    DirectionalSurgeParams, DisturbanceParams, RoadSlowdownParams,
    TemporaryLaneClosureParams, disturbance_spec,
)
from mmarl_custom.envs.sumo.disturbances.events import DirectionalSurgeEvent, RoadSlowdownEvent, TemporaryLaneClosureEvent
from mmarl_custom.envs.sumo.disturbances.playbook import DisturbancePlaybook


def fake_env() -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(begin_time=57600),
                           root_env=SimpleNamespace(sim_step=57600, sumo=Mock()))


def test_surge_demand_is_deterministic_and_windowed() -> None:
    env = fake_env()
    event = DirectionalSurgeEvent(DirectionalSurgeParams(
        name='a', start_s=10, end_s=40, source_edge='a', route_edges=['a', 'b'], extra_vehicles_per_s=.1,
    ))
    event.on_reset(env, {})
    event.before_step(env, [], {})
    env.root_env.sumo.vehicle.add.assert_not_called()
    env.root_env.sim_step += 10
    event.before_step(env, [], {})
    assert [c.kwargs['depart'] for c in env.root_env.sumo.vehicle.add.call_args_list] == [
        '57610.000000000', '57620.000000000', '57630.000000000',
    ]
    event.before_step(env, [], {})
    assert env.root_env.sumo.vehicle.add.call_count == 3
    env.root_env.sim_step = 57640
    event.after_step(env, {}, {})
    assert event.finished
    env.root_env.sumo.vehicle.remove.assert_not_called()


def test_closure_restores_restricted_permissions_without_removal() -> None:
    env = fake_env()
    env.root_env.sumo.lane.getAllowed.return_value = ('passenger', 'bus')
    event = TemporaryLaneClosureEvent(TemporaryLaneClosureParams(name='c', start_s=0, end_s=10, lane_id='a_1'))
    event.before_step(env, [], {})
    env.root_env.sumo.lane.setDisallowed.assert_called_once_with('a_1', ['all'])
    env.root_env.sim_step += 10
    event.after_step(env, {}, {})
    env.root_env.sumo.lane.setAllowed.assert_called_once_with('a_1', ['passenger', 'bus'])
    env.root_env.sumo.vehicle.remove.assert_not_called()
    env.root_env.sumo.vehicle.rerouteEffort.assert_not_called()


def test_slowdown_restores_each_lane_original_speed() -> None:
    env = fake_env()
    env.root_env.sumo.edge.getLaneNumber.return_value = 2
    env.root_env.sumo.lane.getMaxSpeed.side_effect = [10., 12.]
    event = RoadSlowdownEvent(RoadSlowdownParams(name='s', start_s=0, end_s=10, edge_id='a', speed_factor=.5))
    event.before_step(env, [], {})
    assert [c.args for c in env.root_env.sumo.lane.setMaxSpeed.call_args_list] == [('a_0', 5.), ('a_1', 6.)]
    env.root_env.sim_step += 10
    event.after_step(env, {}, {})
    assert [c.args for c in env.root_env.sumo.lane.setMaxSpeed.call_args_list][-2:] == [('a_0', 10.), ('a_1', 12.)]


@pytest.mark.parametrize('scenario,count', [('surge', 1), ('slowdown', 1), ('closure', 1), ('multi', 3)])
def test_presets_roundtrip_and_real_episode(scenario: Scenario, count: int) -> None:
    cfg = Ingolstadt21DTDEEnvConfig(num_seconds=60, sumo_warnings=False,
        playbook_specs=[preset(scenario, start_s=10, end_s=30)])
    cfg = cast(Ingolstadt21DTDEEnvConfig, OmegaConf.to_object(OmegaConf.structured(cfg)))
    env = cast(Any, SumoInterfaceFactory().create_env(cfg))
    try:
        for _ in range(2):
            env.seed(9000)
            obs, _, _ = env.reset()
            assert np.asarray(obs).shape == (21, 68)
            assert len(env._events) == count
            sumo = env.root_env.sumo
            speeds = [sumo.lane.getMaxSpeed(f'201089423#0_{i}') for i in range(3)]
            allowed = sumo.lane.getAllowed('128361109#1_1')
            for step in range(6):
                env.step([np.array([0])] * 21)
                if step == 1:
                    if scenario in ('slowdown', 'multi'):
                        assert sumo.lane.getMaxSpeed('201089423#0_1') == pytest.approx(speeds[1]*.5)
                    if scenario in ('closure', 'multi'):
                        assert not sumo.lane.getAllowed('128361109#1_1')
                        assert 'passenger' in sumo.lane.getDisallowed('128361109#1_1')
            assert [sumo.lane.getMaxSpeed(f'201089423#0_{i}') for i in range(3)] == speeds
            assert sumo.lane.getAllowed('128361109#1_1') == allowed
            for event in env._events:
                assert event.finished
                assert [r['elapsed_s'] for r in event.records if r['phase'] in ('start', 'end')] == [10, 30]
                if isinstance(event, DirectionalSurgeEvent):
                    row = next(r for r in event.records if r['phase'] == 'demand_scheduled')
                    assert row['planned_vehicles'] == 2
                    assert len([v for v in sumo.vehicle.getIDList() if v.startswith('mmarl_disturbance_')]) == 2
    finally:
        env.close()


@pytest.mark.parametrize('params,match', [
    (DisturbanceParams(slowdowns=[RoadSlowdownParams(name='bad', edge_id='missing', start_s=0, end_s=10)]), 'missing'),
    (DisturbanceParams(slowdowns=[RoadSlowdownParams(name='bad', edge_id='201089423#0', start_s=1, end_s=10)]), 'align'),
    (DisturbanceParams(slowdowns=[RoadSlowdownParams(name='bad', edge_id='201089423#0', start_s=0, end_s=70)]), 'fit'),
    (DisturbanceParams(closures=[TemporaryLaneClosureParams(name='bad', lane_id='128361109#1_0', start_s=0, end_s=10)]), 'passenger'),
])
def test_invalid_scene_fails_before_effect(params: DisturbanceParams, match: str) -> None:
    cfg = Ingolstadt21DTDEEnvConfig(num_seconds=60)
    # 静态预检不需要启动SUMO。
    with pytest.raises((ValueError, KeyError), match=match):
        cast(DisturbancePlaybook, disturbance_spec(params).build()).on_reset(SimpleNamespace(config=cfg), {})


def test_conflicting_instances_are_rejected() -> None:
    a = RoadSlowdownParams(name='a', edge_id='201089423#0', start_s=0, end_s=20)
    b = replace(a, name='b', start_s=10, end_s=30)
    pb = cast(DisturbancePlaybook, disturbance_spec(DisturbanceParams(slowdowns=[a, b])).build())
    with pytest.raises(ValueError, match='Overlapping'):
        pb.on_reset(SimpleNamespace(config=Ingolstadt21DTDEEnvConfig()), {})


def test_telemetry_counts_dynamic_pending_without_future_schedule() -> None:
    from mmarl_custom.envs.sumo.telemetry import ApproachConfig, SumoApproachSensor

    sensor = SumoApproachSensor.__new__(SumoApproachSensor)
    sensor.root = Mock()
    sensor.root.sim_step = 57620
    sensor.origins = {'original': 'source'}
    sensor.approach = ApproachConfig('signal', 'source', (), ('source', 'next'), (0,))
    sensor.lanes = []
    sensor.root.sumo.simulation.getPendingVehicles.return_value = ['original', 'injected', 'other']
    sensor.root.sumo.vehicle.getRoute.side_effect = [('source', 'target'), ('elsewhere', 'target')]
    sensor.root.sumo.trafficlight.getRedYellowGreenState.return_value = 'G'
    assert sensor.read().source_pending == 2
    assert sensor.root.sumo.vehicle.getRoute.call_count == 2
