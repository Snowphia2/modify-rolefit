import json
import numpy as np

from vsg_bench.controllers import FixedController
from vsg_bench.evaluate import evaluate
from vsg_bench.specs import ScenarioSpec, TaskSpec
from vsg_bench.train_mappo import train


def test_real_118_mappo_checkpoint_freezes_and_exports_json_and_applied_history(tmp_path):
    spec = ScenarioSpec("execution_test", "GRID118-A54", task=TaskSpec(end_s=.04, confirmation_s=.01))
    training = tmp_path/"training"
    report = train(spec, "mappo_stab", 6, training, rollout_steps=4, batch=2, hidden_dim=16)
    assert report["joint_steps"] == 6
    assert len(report["episodes"]) == 1
    assert report["updates"]
    checkpoint = training/"checkpoint.pt"
    result = evaluate(spec, FixedController(), tmp_path/"frozen", checkpoint)
    encoded = json.loads((tmp_path/"frozen/result.json").read_text())
    assert encoded["checkpoint_sha256"] == result["checkpoint_sha256"]
    assert encoded["controller"] == "mappo_stab"
    assert encoded["failed_before_metric_event"] is False
    with np.load(tmp_path/"frozen/signals.npz") as data:
        assert data["applied_parameters"].shape == (4, 54, 2)
    assert (tmp_path/"frozen/source_snapshot/vsg_bench/modeling.py").exists()


def test_source_retirement_mappo_training_freezing_and_actuator_mask(tmp_path):
    from vsg_bench.specs import EventSpec
    from openmodelica_vsg.ieee118.network import Circuit
    spec = ScenarioSpec("retirement_execution", "GRID118-A54",
                        (EventSpec("exit", "source_trip", 69, .01),),
                        TaskSpec(end_s=.04, confirmation_s=.01))
    training = tmp_path/"training"
    report = train(spec, "mappo_stab", 6, training, rollout_steps=4, batch=2, hidden_dim=16)
    assert report["episodes"][0]["min_operating_sources"] == 53
    assert report["agent_steps"] == 320
    assert report["nominal_agent_slots"] == 324
    evaluate(spec, FixedController(), tmp_path/"frozen", training/"checkpoint.pt")
    circuit = Circuit((69,))
    index = np.flatnonzero(circuit.gen_buses == 68)[0]
    baseline = np.array([circuit.baseline_M[index], circuit.baseline_D[index]])
    with np.load(tmp_path/"frozen/signals.npz") as data:
        assert not data["active_agents"][1:, index].any()
        np.testing.assert_array_equal(data["applied_parameters"][1:, index],
                                      np.broadcast_to(baseline, (3, 2)))


def test_real_two_agent33_mappo_freezes_with_three_source_monitors(tmp_path):
    spec=ScenarioSpec('33_execution','GRID33-K2',task=TaskSpec(end_s=.04,confirmation_s=.01))
    report=train(spec,'mappo_stab',6,tmp_path/'trained',rollout_steps=4,batch=2,hidden_dim=16)
    assert report['agent_steps']==12 and report['nominal_agent_slots']==12
    metadata=json.loads((tmp_path/'trained/resolved_config.json').read_text())
    assert metadata['obs_dim']==20 and metadata['state_dim']==38
    assert metadata['modeling']['config']['context_version']==2
    result=evaluate(spec,FixedController(),tmp_path/'frozen',tmp_path/'trained/checkpoint.pt')
    assert result['n_agents']==2 and result['n_monitored_sources']==3
    with np.load(tmp_path/'frozen/signals.npz') as data:
        assert data['frequency'].shape==(5,3)
        assert data['applied_parameters'].shape==(4,2,2)
