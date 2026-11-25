from pathlib import Path
import copy
import numpy as np
import torch
import pytest
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.suite import Suite
from vsg_bench.modeling import ModelingConfig
from vsg_bench.mappo_batch import NativeMAPPOBatch
from vsg_bench.envpool_backend import ROOT


def source():
    task=TaskSpec(end_s=.08,confirmation_s=.01)
    return Suite('batch_train','train',(
      ScenarioSpec('load','GRID33-K2',(EventSpec('load','load_z',28,.01373,amplitude=.2),),task,integration_s=.0001),
      ScenarioSpec('fault','GRID33-K2',(EventSpec('fault','three_phase_ground_fault',28,.02,.0357),),task,integration_s=.000025)))


def test_native_causal_batch_reset_and_snapshot(tmp_path):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):pytest.skip('Native extension required')
    config=ModelingConfig(information_mode='common_causal',deviation_window_s=.02)
    a=NativeMAPPOBatch(source(),config,3,2,seed=7)
    b=NativeMAPPOBatch(source(),config,3,2,seed=7)
    try:
        rng=np.random.default_rng(14)
        for step in range(11):
            if step==4:
                before=a.physics.snapshot()
                a.reset([0])
                after=a.physics.snapshot()
                for slot in [1,2]:assert torch.equal(before['slots'][slot],after['slots'][slot])
            actions=rng.uniform(-1,1,(3,2,2))
            r=a.step(actions)
            for slot,builder in enumerate(a.builders):
                assert builder.last_time==a.physics.signals[slot]['time'][0]
            if step==5:
                saved=a.snapshot();torch.save(saved,tmp_path/'batch.pt')
                b.restore(torch.load(tmp_path/'batch.pt',weights_only=True))
                np.testing.assert_array_equal(a.observations,b.observations)
            if step>5:
                other=b.step(actions)
                for key in ['observations','states','rewards','terminated','active_agents','operating_sources']:
                    np.testing.assert_array_equal(r[key],other[key])
            ended=np.flatnonzero(r['terminated'])
            if len(ended):
                with pytest.raises(RuntimeError,match='reset'):a.step(actions)
                a.reset(ended)
                if step>=5:
                    b.reset(ended)
                    np.testing.assert_array_equal(a.observations,b.observations)
        bad=copy.deepcopy(a.snapshot());bad['commands'][1]=torch.tensor([float('nan')])
        before=a.physics.snapshot()
        with pytest.raises(ValueError):a.restore(bad)
        after=a.physics.snapshot()
        for x,y in zip(before['slots'],after['slots'],strict=True):assert torch.equal(x,y)
    finally:a.close();b.close()
