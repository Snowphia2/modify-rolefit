import numpy as np
import pytest
import torch
from openmodelica_vsg.ieee118.network import Circuit, OMEGA, BASE
from openmodelica_vsg.ieee118.plant import FaultPlant
from openmodelica_vsg.ieee118.env import FaultEnv, FaultConfig
from openmodelica_vsg.ieee118.mappo import MAPPOPolicy
from openmodelica_vsg.ieee118.train import duration_grid, sample_durations


def test_power_flow_and_three_phase_balance():
    c = Circuit()
    assert c.ng == 54 and c.nl == 186 and c.nx == 1350
    assert c.pf_residual < 1e-8 and c.steady_residual < 1e-4
    assert abs(c.pset_w.sum()/1e6-4374.862871888) < 1e-6
    p = FaultPlant(1)
    assert np.max(abs(p.observe()['power'][0]-c.pset_w)) < 1e-5
    assert np.max(abs(p.observe()['voltage'][0]/22000-abs(c.v0))) < 1e-12
    for _ in range(100): p.step(p.baseline_M[None], p.baseline_D[None])
    assert np.ptp(p.observe()['frequency']) < 1e-6
    assert p.first_slip[0] < 0


def test_two_independent_breakers_continuity_and_passivity():
    c = Circuit((69,89))
    before = c.matrix((0,0)); fault = c.matrix((7,7))-before
    assert np.linalg.eigvalsh(fault.toarray()).max() <= 1e-9
    p = FaultPlant(1, fault_buses=(69,89), fault_on=0)
    p.reset(durations=[.005]); initial = p.x.copy(); p._events()
    np.testing.assert_array_equal(p.masks, [[7,7]])
    np.testing.assert_array_equal(p.x, initial)
    for _ in range(4): p.step(p.baseline_M[None], p.baseline_D[None])
    assert (p.actual_open > .005).all() and not p.mask.any()
    assert np.isfinite(p.x).all()


def test_agent_dimensions_actions_and_absorbing_failure():
    p = FaultPlant(2); env = FaultEnv(p, FaultConfig(horizon_s=.03))
    obs, state = env.reset(durations=[0,0])
    assert obs.shape == (2,54,65) and state.shape == (2,594)
    policy = MAPPOPolicy(65,594,54)
    actions = policy.act(torch.from_numpy(obs),torch.from_numpy(state))[0]
    assert actions.shape == (2,54,2)
    p.first_slip[0] = 0.
    _, _, reward, terminated, truncated, info = env.step(np.zeros((2,54,2)))
    assert terminated[0] and not truncated.any()
    assert not info['episodes'][0]['success'] and reward[0] < 0
    env.reset([0], durations=[0]); assert p.first_slip[0] < 0


def test_uniform_clock_and_grid():
    rng = np.random.default_rng(7)
    values = sample_durations(rng, (0,.1), 100000)
    assert values.min() == 0 and values.max() == .1
    assert abs(values.mean()-.05) < .0005
    assert len(duration_grid(.6,.7)) == 11
    assert duration_grid(.6,.7)[-1] == .7
    with pytest.raises(ValueError): sample_durations(rng,(.10001,.2),1)
    with pytest.raises(ValueError): duration_grid(.61,.625)


def test_rollout_update_has_54_agents_and_changes_weights():
    from openmodelica_vsg.ieee118.mappo import MAPPORollout, PPOConfig
    torch.set_num_threads(1)
    torch.manual_seed(7)
    policy = MAPPOPolicy(65,594,54)
    obs = torch.randn(4,2,54,65)
    states = torch.randn(4,2,594)
    batch = [policy.act(obs[i],states[i]) for i in range(4)]
    rollout = MAPPORollout(observations=obs,states=states,
                          raw_actions=torch.stack([b[1] for b in batch]),
                          logprobs=torch.stack([b[2] for b in batch]),
                          values=torch.stack([b[3] for b in batch]),
                          rewards=torch.randn(4,2),next_values=torch.zeros(4,2),
                          terminated=torch.zeros(4,2,dtype=torch.bool),
                          truncated=torch.zeros(4,2,dtype=torch.bool))
    before = policy.actor[0].weight.detach().clone()
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    result = policy.update(rollout,optimizer,PPOConfig(epochs=1,minibatch_size=8,target_kl=None))
    assert result['updates'] == 1 and np.isfinite(result['policy_loss'])
    assert not torch.equal(before,policy.actor[0].weight)


def test_wide_initial_interval_only_two_probes_then_grid_retention():
    from openmodelica_vsg.ieee118.frontier import evaluation_durations
    state = dict(initial_range=[0,.5],initial_eval_durations=[.4,.5])
    assert evaluation_durations(state,.5) == [.4,.5]
    assert evaluation_durations(state,.6) == [.4]+duration_grid(.5,.6)
    assert evaluation_durations(state,.7) == [.4]+duration_grid(.5,.7)
    assert evaluation_durations(dict(initial_range=[0,.1]),.2) == duration_grid(0,.2)


def test_sliding_window_and_single_full_batch_four_epochs():
    from openmodelica_vsg.ieee118.scripts.sliding_frontier import window
    from openmodelica_vsg.ieee118.mappo import MAPPORollout, PPOConfig
    assert window(1.02) == (1.01,1.03)
    assert window(1.03) == (1.02,1.04)
    assert window(1.04) == (1.03,1.05)
    torch.set_num_threads(1)
    policy=MAPPOPolicy(65,594,54)
    obs=torch.randn(3,2,54,65);state=torch.randn(3,2,594)
    batches=[policy.act(obs[i],state[i]) for i in range(3)]
    rollout=MAPPORollout(observations=obs,states=state,
        raw_actions=torch.stack([r[1] for r in batches]),logprobs=torch.stack([r[2] for r in batches]),
        values=torch.stack([r[3] for r in batches]),rewards=torch.randn(3,2),next_values=torch.zeros(3,2),
        terminated=torch.zeros(3,2,dtype=torch.bool),truncated=torch.zeros(3,2,dtype=torch.bool))
    optimizer=torch.optim.Adam(policy.parameters(),lr=3e-4)
    calls=[]
    original=optimizer.step
    def counted_step(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    optimizer.step=counted_step
    result=policy.update(rollout,optimizer,PPOConfig(epochs=4,minibatch_size=6,target_kl=None))
    assert result['updates']==4 and len(calls)==4
