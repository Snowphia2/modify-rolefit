import json
import pytest
from vsg_bench.specs import EventSpec
from vsg_bench.wind_probe_events import read_events,validate_events


def test_electrical_fault_uses_shared_event_identity_and_horizon(tmp_path):
    path=tmp_path/'events.json'
    event=EventSpec('fault','three_phase_ground_fault',3,.05,.1)
    path.write_text(json.dumps(dict(events=[vars(event)])))
    events=read_events(path);assert events==(event,)
    validate_events(events,.2)
    with pytest.raises(ValueError,match='clearing'):validate_events(events,.1)
    with pytest.raises(ValueError,match='Duplicate'):validate_events((event,event),.2)
    assert read_events(None)==()


def test_wind_device_exit_is_distinct_from_colocated_vsg(tmp_path):
    from vsg_bench.specs import ScenarioSpec,TaskSpec
    from vsg_bench.wind_probe_events import split_events
    wind=EventSpec('W2_exit','wind_trip',2,.02,unit='wind_index')
    vsg=EventSpec('ES2_exit','source_trip',31,.03)
    electrical,exits=split_events((wind,vsg))
    assert electrical==(vsg,) and exits[1]==.02 and exits[0]==-1
    with pytest.raises(ValueError,match='Duplicate'):split_events((wind,),.02)
    with pytest.raises(ValueError,match='one-based'):EventSpec('bad','wind_trip',31,.02,unit='wind_index')
    with pytest.raises(ValueError,match='supported only'):ScenarioSpec('bad','GRID118-A54',(wind,),TaskSpec(end_s=.1,confirmation_s=.01))
    ScenarioSpec('valid','GRID39-Y8',(wind,vsg),TaskSpec(end_s=.1,confirmation_s=.01),initialization='wind39_declared_pll_prepared')
