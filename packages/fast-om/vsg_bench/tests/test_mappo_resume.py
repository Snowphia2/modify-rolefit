import torch
import pytest
from vsg_bench.specs import ScenarioSpec, TaskSpec, EventSpec
from vsg_bench.train_mappo import train
from vsg_bench.modeling import PROFILES
from vsg_bench.tests.test_ppo_resume import equal


@pytest.mark.parametrize('method', list(PROFILES))
@pytest.mark.parametrize('information_mode', ['legacy', 'common_causal'])
def test_shared_mappo_resume_preserves_causal_windows_and_partial_rollout(tmp_path, method, information_mode):
    spec = ScenarioSpec('mappo_resume', 'GRID33-K2',
                        (EventSpec('load', 'load_z', 11, .01, amplitude=1),),
                        TaskSpec(end_s=.04, confirmation_s=.01), integration_s=.0001)
    a = train(spec, method, 9, tmp_path/'full', seed=11, rollout_steps=4, batch=2, hidden_dim=8, deviation_window_s=.02, information_mode=information_mode)
    partial = train(spec, method, 3, tmp_path/'first', seed=11, rollout_steps=4, batch=2,
                    hidden_dim=8, deviation_window_s=.02, preserve_rollout=True, information_mode=information_mode)
    assert partial['pending_rollout_steps'] == 3
    b = train(spec, method, 6, tmp_path/'resumed', resume=tmp_path/'first/checkpoint.pt')
    assert a['updates'] == b['updates']
    assert [r['step'] for r in a['updates']] == [4, 8, 9]
    assert a['episodes'] == b['episodes']
    x = torch.load(tmp_path/'full/checkpoint.pt', weights_only=True)
    y = torch.load(tmp_path/'resumed/checkpoint.pt', weights_only=True)
    for key in ('policy', 'optimizer', 'runner_state'):
        equal(x[key], y[key])


def test_mappo_resume_with_retired_actor_keeps_team_critic_and_masks(tmp_path):
    spec = ScenarioSpec('retire', 'GRID33-K2', (EventSpec('exit', 'source_trip', 18, .02),),
                        TaskSpec(end_s=.04, confirmation_s=.01), integration_s=.0001)
    a = train(spec, 'mappo_stab', 8, tmp_path/'full', seed=3, rollout_steps=4, batch=2, hidden_dim=8, information_mode='common_causal')
    train(spec, 'mappo_stab', 3, tmp_path/'first', seed=3, rollout_steps=4, batch=2,
          hidden_dim=8, preserve_rollout=True, information_mode='common_causal')
    b = train(spec, 'mappo_stab', 5, tmp_path/'resume', resume=tmp_path/'first/checkpoint.pt')
    assert a['updates'] == b['updates']
    assert a['agent_steps'] == b['agent_steps'] < a['nominal_agent_slots']
    x = torch.load(tmp_path/'full/checkpoint.pt', weights_only=True)
    y = torch.load(tmp_path/'resume/checkpoint.pt', weights_only=True)
    for key in ('policy', 'optimizer', 'runner_state'):
        equal(x[key], y[key])


def test_mappo_resume_rejects_changed_config_and_corrupt_window(tmp_path):
    spec = ScenarioSpec('guards', 'GRID33-K2', (), TaskSpec(end_s=.04, confirmation_s=.01), integration_s=.0001)
    train(spec, 'mappo_stab', 3, tmp_path/'first', rollout_steps=4, batch=2, hidden_dim=8,
          preserve_rollout=True)
    checkpoint = tmp_path/'first/checkpoint.pt'
    with pytest.raises(ValueError, match='configuration'):
        train(spec, 'mappo_stab', 1, tmp_path/'changed', resume=checkpoint, gamma=.9)
    assert not (tmp_path/'changed').exists()
    saved = torch.load(checkpoint, weights_only=True)
    saved['runner_state']['modeling']['queue_times'][-1] += .001
    torch.save(saved, tmp_path/'corrupt.pt')
    with pytest.raises(ValueError, match='extrema window'):
        train(spec, 'mappo_stab', 1, tmp_path/'corrupt', resume=tmp_path/'corrupt.pt')


def test_mappo_resume_crosses_curriculum_without_restarting_sampling_clock(tmp_path):
    from vsg_bench.tests.test_curriculum import source
    c = source()
    a = train(c, 'mappo_stab', 12, tmp_path/'full', seed=1, rollout_steps=4, batch=2, hidden_dim=8)
    train(c, 'mappo_stab', 3, tmp_path/'first', seed=1, rollout_steps=4, batch=2, hidden_dim=8,
          preserve_rollout=True)
    b = train(c, 'mappo_stab', 9, tmp_path/'resumed', resume=tmp_path/'first/checkpoint.pt')
    assert a['updates'] == b['updates'] and a['episodes'] == b['episodes']
    assert a['scenario_sampling_history'] == b['scenario_sampling_history']
    assert [r['stage_index'] for r in b['scenario_sampling_history']] == [0, 1, 1, 1]
    x = torch.load(tmp_path/'full/checkpoint.pt', weights_only=True)
    y = torch.load(tmp_path/'resumed/checkpoint.pt', weights_only=True)
    for key in ('policy', 'optimizer', 'runner_state'):
        equal(x[key], y[key])
