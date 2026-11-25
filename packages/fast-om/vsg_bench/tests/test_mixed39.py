import numpy as np
from vsg_bench.mixed39 import Mixed39Circuit,OMEGA,PHASES


def test_mixed39_preparation_preserves_sg_vsg_roles_and_full_electrical_equilibrium():
    c=Mixed39Circuit()
    assert c.nb==39 and c.ng==15
    assert (c.gen_buses[c.sg_indices]+1).tolist()==list(range(30,40))
    assert (c.gen_buses[c.control_indices]+1).tolist()==[4,12,18,21,26]
    assert not set(c.sg_indices)&set(c.control_indices)
    assert np.all(c.vsg_apparent_mva<=30)
    residual=c.k@c.initial+c.b@c.emf_abc-1j*OMEGA*c.e*c.initial
    assert abs(residual).max()<1e-6 and np.all(c.e>=0)
    assert np.any(c.case.bus[:,3]<0)  # Capacitive demand is represented by capacitance.
    current=c.initial.reshape(-1,3)[c.gen_index]
    voltage=c.initial.reshape(-1,3)[c.gen_buses]
    measured=c.base/3*np.real(voltage*np.conj(current)).sum(1)
    np.testing.assert_allclose(measured,c.pset_w,rtol=1e-12,atol=1e-5)
    metadata=c.metadata()
    assert metadata['status']=='electrical_preparation_requires_separate_coupled_runtime_qualification'
    assert 'coupled_dynamic_gate_passed' in metadata['exclusions']
