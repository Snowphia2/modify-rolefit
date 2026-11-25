import numpy as np
import pytest
from vsg_bench.mixed39_plant import Mixed39Plant
from vsg_bench.specs import EventSpec


def baseline(plant,n=1):
    c=plant.circuit
    return np.broadcast_to(np.stack([c.baseline_M[c.control_indices],c.baseline_D[c.control_indices]],axis=-1),(n,5,2)).copy()


def test_coupled_sg_vsg_network_steady_and_actions_keep_sg_slots_outside_policy():
    p=Mixed39Plant(n_envs=2);values=baseline(p,2)
    for _ in range(5):signals=p.step(values)
    assert np.max(abs(signals['frequency']-60))<1e-9
    assert signals['frequency'].shape==(2,15) and signals['control_indices'].tolist()==[10,11,12,13,14]
    np.testing.assert_allclose(signals['sg_mechanical_power_w'],np.broadcast_to(p.circuit.pset_w[:10],(2,10)),atol=.001)
    with pytest.raises(ValueError,match='5 VSG'):p.step(np.ones((2,15,2)))


def test_mixed_load_response_has_governor_dynamics_and_projection_preserves_energy():
    p=Mixed39Plant((EventSpec('load','load_z',2,.02,.08,amplitude=100.),))
    values=baseline(p);p.step(values)
    # Apply the same event at its exact command time to inspect projection.
    p.time[:]=.02;energy=p.x[:,p.circuit.e>0].copy();p._events()
    np.testing.assert_array_equal(p.x[:,p.circuit.e>0],energy)
    p.reset();pm0=p.mechanical_power.copy()
    for _ in range(10):signals=p.step(values)
    assert np.max(abs(signals['frequency']-60))>.0001
    assert np.max(abs(p.mechanical_power-pm0))>100.
    assert np.all(p.mechanical_power>=0) and np.all(p.mechanical_power<=p.circuit.sg_config.maximum_power_w)
    assert [round(row['time_s'],8) for row in p.actual_log]==[.02,.08]
    assert len(signals['active_agents'][0])==15
