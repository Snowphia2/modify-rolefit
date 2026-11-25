import numpy as np
import pytest
from vsg_bench.cases import load_matpower_case


def test_case33_preserves_radial_topology_and_converts_official_units():
    case = load_matpower_case('case33bw')
    assert case.metadata()['closed_source_branches'] == 32
    assert len(case.branch) == 37
    assert case.bus[:,2].sum() == pytest.approx(3.715)
    assert case.bus[:,3].sum() == pytest.approx(2.3)
    assert case.branch[0,2] == pytest.approx(.0922/(12.66**2/10))
    assert case.branch[0,3] == pytest.approx(.047/(12.66**2/10))
    with pytest.raises(ValueError):
        case.bus[0,2] = 1
    tables = case.mutable_tables()
    tables['bus'][0,2] = 1
    assert case.bus[0,2] == 0


@pytest.mark.parametrize('name,n,gens,branches,p,q',[
    ('case9',9,3,9,315.,115.),('case39',39,10,46,6254.23,1387.1)])
def test_transmission_case_sizes_and_demands_are_not_distribution_scaled(name,n,gens,branches,p,q):
    case = load_matpower_case(name)
    assert len(case.bus) == n and len(case.gen) == gens and len(case.branch) == branches
    assert case.bus[:,2].sum() == pytest.approx(p)
    assert case.bus[:,3].sum() == pytest.approx(q)
    assert case.conversions == ()
    assert len(case.source_sha256) == 64 and len(case.source_commit) == 40
