from dataclasses import replace
import numpy as np
import pytest
from vsg_bench.backends import ElectricalBackend
from vsg_bench.policy import FrozenPolicy
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.train_mappo import train


@pytest.mark.parametrize('information_mode',['legacy','common_causal'])
def test_evaluation_task_changes_do_not_redefine_frozen_monitor_or_actions(tmp_path,information_mode):
    spec=ScenarioSpec('train','GRID33-K2',(EventSpec('load','load_z',11,.01,amplitude=1),),
                      TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)
    train(spec,'mappo_stab',4,tmp_path/'trained',rollout_steps=4,batch=2,hidden_dim=8,
          information_mode=information_mode,deviation_window_s=.02)
    changed=replace(spec,scenario_id='survival',task=replace(spec.task,mode='survival',end_s=.06,confirmation_s=.03))
    a,b=ElectricalBackend(spec),ElectricalBackend(changed)
    x,y=a.reset(),b.reset()
    p,q=FrozenPolicy(tmp_path/'trained/checkpoint.pt',a),FrozenPolicy(tmp_path/'trained/checkpoint.pt',b)
    assert q.builder.history.task==spec.task
    assert q.builder.raw_capacity==p.builder.raw_capacity
    for _ in range(3):
        left,right=p.parameters(x),q.parameters(y)
        np.testing.assert_array_equal(left,right)
        assert p.builder.history.d==q.builder.history.d
        x,y=a.advance(left),b.advance(right)
    with pytest.raises(ValueError,match='decision period'):
        FrozenPolicy(tmp_path/'trained/checkpoint.pt',ElectricalBackend(replace(changed,decision_s=.02)))
