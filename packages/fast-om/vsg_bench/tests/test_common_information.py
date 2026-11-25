from dataclasses import replace
import numpy as np
from vsg_bench.backends import ElectricalBackend
from vsg_bench.controllers import RelativeActionAdapter
from vsg_bench.modeling import ModelingConfig, ModelingState, TaskHistory
from vsg_bench.specs import ScenarioSpec, TaskSpec, EventSpec


def test_common_features_match_across_profiles_and_history_reconstructs_summary_after_retirement():
    spec=ScenarioSpec('common','GRID33-K2',(),TaskSpec(end_s=1,confirmation_s=.03),integration_s=.0001)
    backend=ElectricalBackend(spec)
    base=ModelingState(backend,ModelingConfig(information_mode='common_causal',deviation_window_s=.02))
    stab=ModelingState(backend,ModelingConfig(observation='stab',information_mode='common_causal',deviation_window_s=.02))
    adapter=RelativeActionAdapter(backend.baseline,1)
    signals=backend.reset()
    for k in range(15):
        signals['time']=np.array([k*.01])
        signals['frequency']=np.array([[60.+(.03 if k%3==1 else 0),60.+(.02 if k%4==1 else 0),60.]])
        signals['theta']=np.array([[.02*k, .01*k, 0.]])
        signals['active_agents']=np.array([[k<12, True, True]])
        a,c=base.observe(signals,adapter.command)
        b,d=stab.observe(signals,adapter.command)
        np.testing.assert_array_equal(a[...,:-2],b[...,:-2])
        np.testing.assert_array_equal(c[...,:-2],d[...,:-2])
        assert a.shape==b.shape and c.shape==d.shape
        np.testing.assert_array_equal(a[...,-2:],0.)
    history=TaskHistory(backend.n_sources,spec.task,spec.decision_s,.02)
    # Historical active masks are part of the common dataset. Previously
    # measured excess from a retiring source cannot be reconstructed from its
    # current active mask alone.
    for time,f,theta,active in stab.raw_history:
        history.push(dict(time=np.array([time]),frequency=f[None],theta=theta[None],active_agents=active[None]))
    assert history.d==stab.history.d
    assert history.delta_d==stab.history.delta_d
    assert len(stab.raw_history)<15


def test_common_inputs_do_not_depend_on_future_event_schedule():
    task=TaskSpec(end_s=1,confirmation_s=.03)
    a=ScenarioSpec('a','GRID33-K2',(EventSpec('load','load_z',11,.5,amplitude=1),),task,integration_s=.0001)
    b=replace(a,scenario_id='b',events=(EventSpec('other','load_z',28,.7,amplitude=4),))
    values=[]
    for spec in (a,b):
        backend=ElectricalBackend(spec);signals=backend.reset()
        builder=ModelingState(backend,ModelingConfig(observation='stab',information_mode='common_causal'))
        values.append(builder.observe(signals,np.ones((1,2,2))))
    for x,y in zip(*values):np.testing.assert_array_equal(x,y)
