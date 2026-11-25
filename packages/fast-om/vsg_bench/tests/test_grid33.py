from dataclasses import replace
import numpy as np
import pytest
from vsg_bench.backends import ElectricalBackend
from vsg_bench.controllers import FixedController
from vsg_bench.modeling import ModelingState,ModelingConfig
from vsg_bench.signals import control_signals,control_mask
from vsg_bench.specs import ScenarioSpec,EventSpec,TaskSpec


def scenario(events=()):
    return ScenarioSpec('33_test','GRID33-K2',events,TaskSpec(end_s=.04,confirmation_s=.01))


def test_two_actuators_three_monitors_and_external_clock_is_exact():
    backend=ElectricalBackend(scenario())
    signals=backend.reset()
    assert backend.n_agents==2 and backend.n_sources==3
    assert signals['frequency'].shape==(1,3)
    assert control_signals(signals)['frequency'].shape==(1,2)
    params=FixedController(4.,4.).parameters(backend.baseline,1)
    for _ in range(4):signals=backend.advance(params)
    assert signals['frequency'][0,0]==60.
    assert np.max(abs(signals['frequency']-60))<1e-6
    assert backend.plant.circuit.steady_residual<1e-4
    np.testing.assert_array_equal(backend.control_indices,[1,2])


def test_external_grid_exit_preserves_two_agents_and_changes_causal_context():
    spec=scenario((EventSpec('island','source_trip',1,.015),))
    backend=ElectricalBackend(spec);signals=backend.reset()
    builder=ModelingState(backend,ModelingConfig(observation='stab',context_version=2))
    command=np.zeros((1,2,2))
    obs,state=builder.observe(signals,command)
    assert obs.shape==(1,2,20) and state.shape==(1,38)
    assert builder.history.n==3
    assert obs[0,0,-3]==1. # current external-grid connection, before D/dD
    params=FixedController().parameters(backend.baseline,1)
    backend.advance(params);signals=backend.advance(params)
    obs,state=builder.observe(signals,command)
    assert not signals['active_agents'][0,0]
    assert control_mask(signals).all()
    assert obs[0,0,-3]==0.
    assert backend.plant.x.shape==(1,315)
    assert np.isfinite(backend.plant.x).all()
    assert backend.event_log()[0]['time_s']==pytest.approx(.015)


def test_load_edges_restore_the_exact_initial_matrix():
    backend=ElectricalBackend(scenario((EventSpec('pulse','load_z',11,.015,.025,amplitude=5),)))
    k=backend.plant.circuit.k.copy()
    params=FixedController().parameters(backend.baseline,1)
    backend.advance(params);backend.advance(params)
    assert (k-backend.plant.circuit.k).nnz==3
    backend.advance(params)
    assert (k-backend.plant.circuit.k).nnz==0
    assert [r['time_s'] for r in backend.event_log()]==pytest.approx([.015,.025])


def test_no_controllable_sources_can_remain_while_external_grid_is_alive():
    spec=scenario((EventSpec('a','source_trip',18,.01),EventSpec('b','source_trip',33,.01)))
    backend=ElectricalBackend(spec)
    s=backend.advance(FixedController().parameters(backend.baseline,1))
    assert s['active_agents'].sum()==1
    assert not control_mask(s).any()
    assert s['frequency'][0,0]==60.


def test_switch_projection_changes_only_algebraic_coordinates_and_enforces_kcl():
    backend=ElectricalBackend(scenario((EventSpec('load','load_z',18,.01,amplitude=5),)))
    p=backend.plant;c=p.circuit
    before=p.x.copy()
    p.time[:]=.01
    p._events()
    np.testing.assert_array_equal(p.x[:,3*c.nb:],before[:,3*c.nb:])
    residual=c.k[:3*c.nb]@p.x[0]
    assert abs(residual).max()<1e-10
    assert not np.array_equal(p.x[:,:3*c.nb],before[:,:3*c.nb])


def test_static_tie_solves_new_initial_state_and_preserves_original_tables():
    from vsg_bench.grid33 import Circuit33
    base=Circuit33()
    tie=Circuit33(tie=True)
    assert base.nl==37 and tie.nl==38
    assert base.nx==315 and tie.nx==318
    np.testing.assert_array_equal(tie.case.branch[:37],base.case.branch)
    np.testing.assert_array_equal(tie.case.branch[-1,:2],[12,31])
    assert tie.case.branch[-1,10]==1
    assert tie.case.branch[-1,2]*tie.zref==pytest.approx(2.)
    assert tie.case.branch[-1,3]*tie.zref==pytest.approx(2.)
    assert tie.operating_point.residual_pu<1e-8 and tie.steady_residual<1e-4
    assert not np.allclose(base.v0,tie.v0)
    assert tie.manifest()['added_tie']['provenance']=='benchmark_assumption_paper_impedance_missing'
    backend=ElectricalBackend(replace(scenario(),map_id='GRID33-K2-TIE'))
    assert backend.plant.circuit.nl==38
    assert backend.n_agents==2
