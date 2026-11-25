from dataclasses import replace
import numpy as np
import pytest
from vsg_bench.cases import load_matpower_case
from vsg_bench.mixed39 import Mixed39Circuit
from vsg_bench.power_flow import solve_operating_point
from vsg_bench.operating_limits import audit_operating_limits,clip_voltage_setpoints_to_bus_limits,solve_reactive_limited_point


def test_mixed_limits_candidate_resolves_violations_without_mutating_original():
    circuit=Mixed39Circuit();original=circuit.case
    old_bus=original.bus.copy();old_gen=original.gen.copy()
    old=audit_operating_limits(original,circuit.operating_point)
    assert {(e['kind'],e['bus']) for e in old['violations']}=={('generator_q_mvar',37),('bus_voltage_pu',36)}
    case,changes=clip_voltage_setpoints_to_bus_limits(original)
    candidate=solve_reactive_limited_point(case)
    audit=audit_operating_limits(candidate.case,candidate.point)
    assert changes and candidate.conversions and audit['declared_limits_passed']
    assert candidate.point.bus_generation_mva[36].imag==pytest.approx(0,abs=1e-6)
    assert abs(candidate.point.voltage_pu[35])==pytest.approx(1.06,abs=1e-10)
    assert candidate.point.residual_pu<1e-8 and not audit['apparent_generator_ratings_verified']
    np.testing.assert_array_equal(original.bus,old_bus);np.testing.assert_array_equal(original.gen,old_gen)


def test_branch_terminal_power_audit_satisfies_independent_series_losses():
    case=load_matpower_case('case39');point=solve_operating_point(case)
    audit=audit_operating_limits(case,point)
    for data in audit['branches']:
        row=case.branch[data['branch']-1];f,t=row[:2].astype(int)-1
        tap=(row[8] or 1.)*np.exp(1j*np.deg2rad(row[9]))
        series_current=(point.voltage_pu[f]/tap-point.voltage_pu[t])/complex(row[2],row[3])
        expected_loss=row[2]*abs(series_current)**2*case.base_mva
        assert data['from_mw']+data['to_mw']==pytest.approx(expected_loss,abs=1e-7)
    gen=case.gen.copy();gen[0,4]=gen[0,3]+1
    with pytest.raises(ValueError,match='reversed'):solve_reactive_limited_point(replace(case,gen=gen))
