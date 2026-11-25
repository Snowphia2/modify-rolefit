import numpy as np
import pytest
from vsg_bench.native_replay33 import controlled_source
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec


def test_recorded_control_table_is_at_network_scope_and_preserves_retirement():
    spec=ScenarioSpec('replay','GRID33-K2',(
        EventSpec('fault','three_phase_ground_fault',28,.01,.02),
        EventSpec('exit','source_trip',18,.03)),TaskSpec(end_s=.05,confirmation_s=.01))
    times=np.arange(5)*.01
    params=np.broadcast_to([.04,.08],(5,2,2)).copy()
    params[2,0,0]=.07
    source,c=controlled_source(spec,times,params)
    assert source.index('end GroundFault;')<source.index('CombiTimeTable controls')<source.index('\nequation\n')
    assert 'ConstantSegments' in source and 'HoldLastPoint' in source
    assert 'M[2]=controls.y[1]' in source and 'D[3]=controls.y[4]' in source
    assert 'then 0 else' in source and f'then {c.baseline_M[1]:.17g} else M[2]' in source
    assert c.control_indices.tolist()==[1,2]
    bad_times=times.copy();bad_times[2]+=.001
    with pytest.raises(ValueError,match='decision clock'):controlled_source(spec,bad_times,params)
    with pytest.raises(ValueError,match='positive inertia'):controlled_source(spec,times,-params)
