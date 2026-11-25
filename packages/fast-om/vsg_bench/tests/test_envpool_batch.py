"""Several native maps share workers while keeping independent model/episode state."""
from dataclasses import replace
import copy
import numpy as np
import pytest
import torch
from vsg_bench.envpool_batch import NativeGridBatch
from vsg_bench.envpool_backend import EnvPoolElectricalBackend,ROOT
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec


def scenarios(map_id):
    big=map_id=='GRID118-A54'
    task=TaskSpec(mode='survival',end_s=.09,confirmation_s=.01)
    return (
      ScenarioSpec('load',map_id,(EventSpec('load','load_z',28,.01373,.04873,amplitude=20 if big else .2),),task,integration_s=.0001),
      ScenarioSpec('fault_exit',map_id,(EventSpec('fault','three_phase_ground_fault',69 if big else 28,.02,.0357),
        EventSpec('exit','source_trip',69 if big else 18,.05273)),task,integration_s=.000025),
      ScenarioSpec('steady',map_id,(),task,integration_s=.0001))


@pytest.mark.parametrize('map_id',['GRID33-K2','GRID33-K2-TIE','GRID118-A54'])
def test_independent_models_clocks_and_local_reset(tmp_path,map_id):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):pytest.skip('Native extension required')
    specs=scenarios(map_id)
    batch=NativeGridBatch(specs,3,2,model_dir=tmp_path)
    singles=[EnvPoolElectricalBackend(s,model_dir=tmp_path) for s in specs]
    try:
        for single in singles:single.reset()
        rng=np.random.default_rng(33)
        for step in range(9):
            if step==4:
                singles[0].close();singles[0]=EnvPoolElectricalBackend(specs[1],model_dir=tmp_path);singles[0].reset()
                before=[row.clone() for row in batch.snapshot()['slots']]
                batch.reset([0],[1])
                after=batch.snapshot()['slots']
                assert torch.equal(before[1],after[1]) and torch.equal(before[2],after[2])
            values=np.stack([s.baseline*np.exp(rng.uniform(-1,1,s.baseline.shape)) for s in singles])
            observed=batch.advance(values)
            for i,single in enumerate(singles):
                expected=single.advance(values[i:i+1])
                for key in expected:np.testing.assert_array_equal(observed[i][key],expected[key])
                assert batch.views[i].event_log()==single.event_log()
        assert batch.signals[0]['time'][0]<batch.signals[1]['time'][0]
    finally:
        batch.close()
        for single in singles:single.close()


def test_batch_snapshot_different_models_and_clocks(tmp_path):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):pytest.skip('Native extension required')
    specs=scenarios('GRID33-K2')
    a=NativeGridBatch(specs,3,2,model_dir=tmp_path);b=NativeGridBatch(specs,3,2,model_dir=tmp_path)
    try:
        values=np.stack([v.baseline for v in a.views])
        for _ in range(6):a.advance(values)
        a.reset([0],[2]);saved=a.snapshot()
        actual=b.restore(saved)
        for x,y in zip(a.signals,actual,strict=True):
            for key in x:np.testing.assert_array_equal(x[key],y[key])
        for _ in range(3):
            a.advance(values);b.advance(values)
            for x,y in zip(a.signals,b.signals,strict=True):
                for key in x:np.testing.assert_array_equal(x[key],y[key])
        before=b.snapshot();bad=copy.deepcopy(before);bad['slots'][1][9]=999
        with pytest.raises(RuntimeError):b.restore(bad)
        after=b.snapshot()
        for x,y in zip(before['slots'],after['slots'],strict=True):assert torch.equal(x,y)
        assert torch.equal(before['model_ids'],after['model_ids'])
    finally:a.close();b.close()
