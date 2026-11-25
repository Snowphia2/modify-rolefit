import numpy as np
from vsg_bench.wind39 import Wind39Circuit,WIND_BUSES
from vsg_bench.cases import load_matpower_case
from vsg_bench.mixed39 import Mixed39Circuit,OMEGA


def test_wind39_roles_positive_physical_demands_and_coupled_initial_balance():
    c=Wind39Circuit();original=load_matpower_case('case39')
    assert c.ng==10 and len(c.sg_indices)==2 and len(c.control_indices)==8
    assert (c.gen_buses[c.sg_indices]+1).tolist()==[38,39]
    assert tuple(c.gen_buses[c.control_indices]+1)==WIND_BUSES
    assert tuple(c.wind_buses+1)==WIND_BUSES
    np.testing.assert_array_equal(c.physical_bus[:,2:5],original.bus[:,2:5])
    assert (c.load_g>=0).all()
    assert c.residual_without_norton>1 and c.steady_residual<1e-6
    assert (c.e[np.repeat(3*c.wind_buses,1)]>0).all()
    residual=c.k@c.initial-1j*OMEGA*c.e*c.initial+c.b@c.emf_abc+c.initial_norton_injection
    assert max(abs(residual))<1e-6
    metadata=c.metadata()
    assert metadata['declared_initial_limit_audit']['declared_limits_passed']
    assert not metadata['envpool_integration_complete'] and not metadata['coupled_grid_qualification']


def test_ordinary_mixed39_default_does_not_acquire_wind_injection():
    c=Mixed39Circuit('declared_limits_prepared')
    assert not c.initial_current_injections_mva
    np.testing.assert_array_equal(c.initial_norton_injection,0)
    np.testing.assert_array_equal(c.physical_bus,c.case.bus)
    assert c.ng==15 and len(c.control_indices)==5
    assert c.steady_residual<1e-6


def test_wind39_native_has_pll_current_state_and_separate_wind_exit():
    import pytest
    from vsg_bench.native_wind39 import generate
    c=Wind39Circuit();source=generate(c,.1)
    assert 'der(angle)=' in source and 'der(id)=' in source and 'der(iq)=' in source
    assert 'der(vd)=' in source and 'der(integrator)=' in source
    assert 'wind2.online=time<0.10000000000000001;' in source
    assert 'wind1.online=true;' in source
    assert 'Real mechanicalPower[2]' in source
    for bus in c.wind_buses:
        for phase in range(3):
            line=next(line for line in source.splitlines() if f'*der(x[{3*bus+phase+1}])=' in line)
            assert '.current[' in line
    with pytest.raises(ValueError):generate(c,.1,9)
