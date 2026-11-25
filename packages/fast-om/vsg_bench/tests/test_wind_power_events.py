import numpy as np
import pytest
from vsg_bench.specs import EventSpec,ScenarioSpec
from vsg_bench.wind39 import Wind39Circuit
from vsg_bench.wind_probe_events import split_events,power_schedule,power_commands,validate_events


def test_power_ramp_and_pulse_reference_units_device_identity_and_availability():
    c=Wind39Circuit();base=c.wind_power_mva.real*1e6
    events=(EventSpec('ramp','wind_power',2,.02,.07,-10.,ramp_s=.01),)
    assert split_events(events)[0]==()
    times=np.array([0,.02,.025,.03,.069,.07,.08])
    commands=power_commands(c,events,times)
    np.testing.assert_allclose(commands[:,1]-base[1],[0,0,-5e6,-10e6,-10e6,0,0],atol=1e-7)
    np.testing.assert_array_equal(commands[:,0],np.full(len(times),base[0]))
    with pytest.raises(ValueError,match='availability'):
        power_schedule(c,(EventSpec('increase','wind_power',2,.02,amplitude=1.),))
    with pytest.raises(ValueError,match='Overlapping'):
        power_schedule(c,events+(EventSpec('overlap','wind_power',2,.04,.08,-1.),))
    with pytest.raises(ValueError,match='finish'):
        validate_events((EventSpec('long_ramp','wind_power',2,.02,amplitude=-1.,ramp_s=.1),),.1)


def test_power_event_schema_rejects_ambiguous_units_and_wrong_map():
    with pytest.raises(ValueError,match='delta MW'):
        EventSpec('bad','wind_power',2,.02,unit='wind_index')
    with pytest.raises(ValueError,match='ramp completes'):
        EventSpec('bad','wind_power',2,.02,.03,-1.,ramp_s=.01)
    with pytest.raises(ValueError,match='only to wind power'):
        EventSpec('bad','load_z',2,.02,amplitude=1.,ramp_s=.01)
    with pytest.raises(ValueError,match='Wind events'):
        ScenarioSpec('bad','GRID118-A54',(EventSpec('bad','wind_power',2,.02,amplitude=-1.),))


def test_wind_load_admission_uses_physical_demand_instead_of_net_powerflow_table(tmp_path):
    from vsg_bench.mixed39_plant import Mixed39Plant
    from vsg_bench.envpool_models_mixed39 import export
    c=Wind39Circuit()
    assert c.case.bus[29,2]<0 and c.physical_bus[29,2]==0
    plant=Mixed39Plant((EventSpec('load','load_z',30,.02,.04,20.),),circuit=c,
        initialization='declared_limits_prepared')
    export(plant,tmp_path/'physical_load.bin')
    assert (tmp_path/'physical_load.bin').is_file()
    bad=Mixed39Plant((EventSpec('load','load_z',30,.02,.04,-1.),),circuit=Wind39Circuit(),
        initialization='declared_limits_prepared')
    with pytest.raises(ValueError,match='original demand'):export(bad,tmp_path/'invalid.bin')


def test_real_envpool_power_pulse_has_filter_lag_and_keeps_devices_online(tmp_path):
    from vsg_bench.native_backend import native_backend
    from vsg_bench.specs import TaskSpec
    e=EventSpec('pulse','wind_power',2,.002,.008,-10.,ramp_s=.002)
    s=ScenarioSpec('wind_pulse','GRID39-Y8',(e,),TaskSpec(end_s=.01,confirmation_s=.002),
        decision_s=.001,integration_s=.00001,initialization='wind39_declared_pll_prepared')
    b=native_backend(s,model_dir=tmp_path)
    try:
        initial=b.reset();base=initial['wind_state'][0,1,0]
        for _ in range(4):r=b.advance(b.baseline[None])
        assert r['wind_power_command_w'][0,1]==base-1e7
        assert base-1e7<r['wind_state'][0,1,0]<base
        saved=b.electrical_snapshot()
        for _ in range(4):r=b.advance(b.baseline[None])
        assert r['wind_operating'].all() and b.active_agents.all()
        assert r['wind_power_command_w'][0,1]==base
        assert r['wind_state'][0,1,0]<base
        assert [row['active'] for row in b.event_log()]==[True,False]
        b.restore_snapshot(saved)
        for _ in range(4):actual=b.advance(b.baseline[None])
        for key in r:np.testing.assert_array_equal(actual[key],r[key])
    finally:b.close()
