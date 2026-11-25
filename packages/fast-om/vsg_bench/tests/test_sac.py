import numpy as np
import torch

from vsg_bench.algorithms.sac import IndependentSAC, SACConfig


def test_independent_sac_targets_and_actor_update_from_finite_replay():
    cfg = SACConfig(hidden=(16, 16), batch=8, capacity=16)
    sac = IndependentSAC(2, 3, cfg, seed=7)
    rng = np.random.default_rng(7)
    for agent in sac.agents:
        for k in range(16):
            agent.replay.add(rng.normal(size=3), rng.uniform(-1, 1, size=2), -1.,
                             rng.normal(size=3), k % 3 == 0)
    assert sac.agents[0].actor is not sac.agents[1].actor
    before = [p.detach().clone() for p in sac.agents[0].actor.parameters()]
    target_before = [p.detach().clone() for p in sac.agents[0].targets.parameters()]
    report = sac.agents[0].update()
    assert np.isfinite(list(report.values())).all()
    assert any(not torch.equal(a, b) for a, b in zip(before, sac.agents[0].actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(target_before, sac.agents[0].targets.parameters()))
    assert all(not p.requires_grad for p in sac.agents[0].targets.parameters())
    actions = sac.act(np.zeros((1, 2, 3), np.float32), deterministic=True)
    assert actions.shape == (1, 2, 2)
    assert (np.abs(actions) <= 1).all()


def test_sac_checkpoint_restores_ring_replay_and_exact_next_learning_update(tmp_path):
    cfg=SACConfig(hidden=(8,8),batch=4,capacity=7)
    original=IndependentSAC(2,3,cfg,seed=13)
    rng=np.random.default_rng(11)
    for agent in original.agents:
        for k in range(11):
            agent.replay.add(rng.normal(size=3),rng.uniform(-1,1,size=2),float(k),rng.normal(size=3),k%2==0)
        agent.update()
    path=tmp_path/'learner.pt'
    torch.save(original.training_state_dict(),path)
    saved=torch.load(path,weights_only=True)
    reports=[agent.update() for agent in original.agents]
    states=[agent.state_dict() for agent in original.agents]
    restored=IndependentSAC(2,3,cfg,seed=999)
    restored.load_training_state_dict(saved)
    restored_reports=[agent.update() for agent in restored.agents]
    assert reports==restored_reports
    for expected,agent in zip(states,restored.agents):
        for name in ('actor','critics','targets'):
            for key,value in expected[name].items():
                torch.testing.assert_close(value,agent.state_dict()[name][key],rtol=0,atol=0)
        torch.testing.assert_close(expected['log_alpha'],agent.log_alpha,rtol=0,atol=0)
        assert agent.replay.position==4 and agent.replay.size==7
        for name,array in expected['replay']['data'].items():
            torch.testing.assert_close(array,agent.replay.state_dict()['data'][name],rtol=0,atol=0)
        assert expected['replay']['rng_json']==agent.replay.state_dict()['rng_json']


def test_invalid_replay_transition_cannot_partially_modify_buffer():
    import pytest
    from vsg_bench.algorithms.sac import Replay
    replay=Replay(4,3,2,1)
    replay.add(np.ones(3),np.zeros(2),1.,np.zeros(3),False)
    before=replay.state_dict()
    with pytest.raises(ValueError):
        replay.add(np.ones(3)*9,np.ones(2),1.,np.full(3,np.nan),False)
    assert replay.position==1 and replay.size==1
    for key,value in before['data'].items():
        torch.testing.assert_close(value,replay.state_dict()['data'][key],rtol=0,atol=0)
