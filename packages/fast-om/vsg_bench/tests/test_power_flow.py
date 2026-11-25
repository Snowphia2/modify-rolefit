from dataclasses import replace
import numpy as np
import pytest
from vsg_bench.cases import load_matpower_case
from vsg_bench.power_flow import solve_operating_point


@pytest.mark.parametrize('name',['case33bw','case9','case39'])
def test_operating_point_generation_balances_load_and_series_losses(name):
    case=load_matpower_case(name)
    result=solve_operating_point(case)
    loss=0.
    for line in case.branch:
        if not line[10]:continue
        f,t=line[:2].astype(int)-1
        tap=(line[8] or 1.)*np.exp(1j*np.deg2rad(line[9]))
        current=(result.voltage_pu[f]/tap-result.voltage_pu[t])/complex(line[2],line[3])
        loss+=line[2]*abs(current)**2*case.base_mva
    loss+=np.sum(case.bus[:,4]*abs(result.voltage_pu)**2)
    assert result.bus_generation_mva.real.sum()-case.bus[:,2].sum()==pytest.approx(loss,abs=1e-7)
    assert result.residual_pu<1e-8
    for source in case.gen[case.gen[:,7]!=0]:
        node=int(source[0])-1
        if case.bus[node,1] in (2,3):
            assert abs(result.voltage_pu[node])==pytest.approx(source[5],abs=1e-10)
    with pytest.raises(ValueError):result.voltage_pu[0]=0


def test_open_radial_branch_requires_new_island_operating_point():
    case=load_matpower_case('case33bw')
    branches=case.branch.copy()
    branches[0,10]=0
    with pytest.raises(ValueError,match='Disconnected maps'):
        solve_operating_point(replace(case,branch=branches))
