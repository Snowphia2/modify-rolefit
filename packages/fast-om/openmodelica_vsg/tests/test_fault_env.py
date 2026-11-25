import numpy as np
from openmodelica_vsg.marl.fault_env import FaultEnv,FaultConfig,recovery_metrics,recovered
from openmodelica_vsg.marl.fault_plant import FaultPlant

class FakePlant:
    n_envs=1; dt=.01
    baseline_M=np.array([.2,.02,.2]+[.02]*7)
    baseline_D=np.array([.2,.02]+[.2]*8)
    duration=np.array([.7]); mask=np.array([0]); actual_open=np.full((1,3),-1.)
    x=np.zeros((1,2)); first_slip=np.array([-1.])
    def reset(self,indices=None,durations=None):
        self.t=0.; self.first_slip[:]=-1
        return self.observe()
    def observe(self):
        self.time=np.array([self.t])
        return dict(frequency=np.full((1,10),60.),theta=np.full((1,10),self.t*120*np.pi),
                    power=np.zeros((1,10)),source_voltage=np.ones((1,10))*22000,voltage=np.ones((1,39))*22000,time=np.array([self.t]))
    def step(self,M,D): self.t+=self.dt; return self.observe()

def test_terminal_success_and_zero_action_preserves_machine_baseline():
    plant=FakePlant(); env=FaultEnv(plant,FaultConfig(horizon_s=.03,window_s=.02))
    for _ in range(3): obs,state,r,term,trunc,info=env.step(np.zeros((1,10,2)))
    assert term[0] and not trunc[0] and info['episodes'][0]['success']
    assert abs(info['episodes'][0]['episode_return']-1)<1e-7
    np.testing.assert_array_equal(env.M[0],plant.baseline_M)
    assert obs.shape==(1,10,21) and state.shape==(1,110)

def test_pairwise_failure_and_terminal_timeout_are_penalized():
    plant=FakePlant(); env=FaultEnv(plant,FaultConfig(horizon_s=.03,window_s=.02))
    plant.first_slip[:]=.005
    _,_,r,term,_,info=env.step(np.zeros((1,10,2)))
    assert term[0] and info['episodes'][0]['reason']=='pole_slip' and r[0]<0
    env.reset(); env.config=FaultConfig(horizon_s=.03,window_s=.02,sync_hz=0.)
    for _ in range(3): _,_,r,term,trunc,info=env.step(np.zeros((1,10,2)))
    assert info['episodes'][0]['reason']=='timeout_unsettled' and term[0] and not trunc[0]

def test_common_oscillation_and_angle_drift_fail_even_when_frequencies_match():
    cfg=FaultConfig(); f=np.ones((201,10))*60; theta=np.zeros_like(f)
    assert recovered(recovery_metrics(f,theta),cfg)
    f+=np.linspace(0,.02,201)[:,None]
    assert not recovered(recovery_metrics(f,theta),cfg)
    f[:]=60; theta[:,3]=np.linspace(0,.02,201)
    assert not recovered(recovery_metrics(f,theta),cfg)

def test_breakers_open_individually_after_command_sample():
    plant=FaultPlant.__new__(FaultPlant)
    plant.n_envs=1; plant.time=np.array([10.7]); plant.duration=np.array([.7]); plant.fault_on=10.
    plant.mask=np.array([7]); plant.sign_at_command=np.zeros((1,3)); plant.actual_open=np.full((1,3),-1.)
    plant._breaker_current=lambda ids,mask:np.array([[1.,-1.,1.]])
    plant._events(); assert plant.mask[0]==7
    plant.time[:]=10.7001; plant._breaker_current=lambda ids,mask:np.array([[-1.,-1.,1.]])
    plant._events(); assert plant.mask[0]==6 and plant.actual_open[0,0]==10.7001
    plant.time[:]=10.7002; plant._breaker_current=lambda ids,mask:np.array([[0.,1.,-1.]])
    plant._events(); assert plant.mask[0]==0
    np.testing.assert_allclose(plant.actual_open,[[10.7001,10.7002,10.7002]])

def test_substep_detects_slip_between_two_nonreference_machines():
    plant=FaultPlant.__new__(FaultPlant)
    plant.n_envs=1; plant.h=.001; plant.dt=.01; plant.fault_on=10.
    plant.time=np.zeros(1); plant.duration=np.zeros(1); plant.mask=np.zeros(1,dtype=int)
    plant.theta=np.zeros((1,10)); plant.ref_theta=np.zeros((1,10))
    plant.first_slip=np.full(1,-1.); plant.max_slip=np.zeros(1)
    plant.networks={(0,.001):None,(0,.0001):None}; plant._events=lambda:None
    def advance(ids,network,M,D):
        plant.theta[ids,1]+=.11*np.pi
        plant.theta[ids,2]-=.11*np.pi
    plant._substep=advance; plant.observe=lambda:{}
    plant.step(np.ones((1,10)),np.ones((1,10)))
    assert plant.first_slip[0]>.0 and plant.first_slip[0]<=.01+1e-12
    assert plant.max_slip[0]>=2*np.pi
    assert np.max(abs(plant.theta[0]-plant.theta[0,0]))<2*np.pi

def test_nonfinite_physics_is_not_labeled_as_physical_failure():
    plant=FakePlant(); env=FaultEnv(plant)
    plant.x[:]=np.nan
    _,_,_,_,_,info=env.step(np.zeros((1,10,2)))
    assert info['invalid_transition'][0] and not info['episodes']
    plant.x[:]=0

def test_local_voltage_uses_machine_branch_order():
    plant=FakePlant();env=FaultEnv(plant)
    env.state['source_voltage']=np.arange(1,11)[None,:]*22000.
    env.state['voltage'][:]=999999.
    obs,_=env.observation()
    np.testing.assert_array_equal(obs[0,:,5],np.arange(1,11))

def test_survival_objective_has_no_terminal_recovery_penalty():
    plant=FakePlant()
    cfg=FaultConfig(horizon_s=.03,window_s=.02,sync_hz=0.,survival_only=True)
    env=FaultEnv(plant,cfg)
    for _ in range(3): _,_,r,term,trunc,info=env.step(np.zeros((1,10,2)))
    episode=info['episodes'][0]
    assert episode['reason']=='survived' and episode['success'] and episode['metrics'] is None
    assert abs(episode['episode_return']-1)<1e-7 and term[0] and not trunc[0]
    env.reset();plant.first_slip[:]=.005
    _,_,r,term,_,info=env.step(np.zeros((1,10,2)))
    assert r[0]<0 and term[0] and info['episodes'][0]['reason']=='pole_slip'

def test_curriculum_duration_validation():
    from openmodelica_vsg.marl.train_fault import curriculum_durations
    import pytest
    assert curriculum_durations([.7,.8])==[.7,.8]
    for values in ([],[.8,.7],[.7,.7],[0.],[-.1],[float('nan')]):
        with pytest.raises(ValueError):curriculum_durations(values)

def test_random_duration_clock_and_dense_evaluation_grid():
    from openmodelica_vsg.marl.train_fault import duration_grid,sample_duration_range
    import pytest
    expected=[.6,.61,.62,.63,.64,.65,.66,.67,.68,.69,.7]
    assert duration_grid(.6,.7,.01)==expected
    a=sample_duration_range(np.random.default_rng(7),[.6,.7],10000)
    b=sample_duration_range(np.random.default_rng(7),[.6,.7],10000)
    np.testing.assert_array_equal(a,b)
    assert a.min()>=.6 and a.max()<=.7 and len(np.unique(a))>900
    np.testing.assert_allclose(a*10000,np.rint(a*10000),atol=1e-8)
    with pytest.raises(ValueError):duration_grid(.6,.705,.01)
    with pytest.raises(ValueError):sample_duration_range(np.random.default_rng(),[.7,.6],1)

def test_cumulative_step_lineage_uses_manifest_history(tmp_path):
    import json
    from openmodelica_vsg.marl.train_fault import cumulative_training_steps
    first=tmp_path/'first';second=tmp_path/'second';first.mkdir();second.mkdir()
    (first/'manifest.json').write_text(json.dumps({'status':'completed','joint_steps':1200000,'args':{'resume':None}}))
    (second/'manifest.json').write_text(json.dumps({'status':'completed','joint_steps':600000,'args':{'resume':str(first/'checkpoint.pt')}}))
    assert cumulative_training_steps(second/'checkpoint.pt')==1800000
