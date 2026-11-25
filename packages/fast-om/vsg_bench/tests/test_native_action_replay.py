from pathlib import Path
import pytest
from vsg_bench.native_action_replay import replay_model
from vsg_bench.mixed39_plant import Mixed39Plant
from vsg_bench.specs import EventSpec


@pytest.mark.parametrize('map_id,initialization,trip,agents',[
    ('GRID39-K5','declared_limits_prepared',4,5),('GRID9-G4','declared_limits_prepared',4,4),
    ('WEAKGRID-Y4','scr2_xr10',3,4)])
def test_recorded_command_model_changes_only_declared_control_equations(map_id,initialization,trip,agents,tmp_path):
    plant=Mixed39Plant((EventSpec('trip','source_trip',trip,.02),),initialization=initialization,map_id=map_id)
    source=replay_model(plant,tmp_path/'table.txt');c=plant.circuit
    assert 'ConstantSegments' in source and 'HoldLastPoint' in source
    for slot,index in enumerate(c.control_indices):
        line=next(line for line in source.splitlines() if f'*der(deltaOmega[{index+1}])=' in line)
        assert f'replay.y[{2*slot+1}]' in line and f'replay.y[{2*slot+2}]' in line
        if c.gen_buses[index]==trip-1:assert 'if time>=0.02 then' in line
    for index in c.sg_indices:
        line=next(line for line in source.splitlines() if f'*der(deltaOmega[{index+1}])=' in line)
        assert 'replay.y[' not in line and 'mechanicalPower[' in line
    for index in c.external_indices:assert f'  der(deltaOmega[{index+1}])=0;' in source
    assert source.count('replay.y[')==2*agents
