import numpy as np
import pytest
from vsg_bench.envpool_backend import EnvPoolElectricalBackend,ROOT
from vsg_bench.independent_batch import NativeIndependentBatch
from vsg_bench.controllers import RelativeActionAdapter
from vsg_bench.train import observations,ring
from vsg_bench.features import kang_reward,yang_reward
from vsg_bench.signals import control_mask,control_signals
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.suite import Suite


@pytest.mark.parametrize('method',['kang_ppo_adapted','yang_sac_adapted'])
def test_parallel_features_and_rewards_match_single_instances(method):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):pytest.skip('Native extension required')
    task=TaskSpec(end_s=.08,confirmation_s=.01)
    source=Suite('reward_match','train',(
      ScenarioSpec('exit','GRID33-K2',(EventSpec('exit','source_trip',18,.03273),),task,integration_s=.0001),
      ScenarioSpec('load_exit','GRID33-K2',(EventSpec('load','load_z',28,.01373,amplitude=.2),EventSpec('exit','source_trip',18,.04273)),task,integration_s=.0001)))
    batch=NativeIndependentBatch(source,method,3,2,seed=3)
    singles=[EnvPoolElectricalBackend(view.scenario) for view in batch.physics.views]
    adapters=[RelativeActionAdapter(single.baseline,1) for single in singles]
    before=[single.reset() for single in singles]
    adjacency=ring(2);rng=np.random.default_rng(55)
    try:
        for _ in range(8):
            action=rng.uniform(-1,1,(3,2,2));result=batch.step(action)
            for slot,single in enumerate(singles):
                parameters=adapters[slot].apply(action[slot:slot+1]);signals=single.advance(parameters)
                observed,raw=observations(signals,before[slot],method,adjacency,adapters[slot].command,task.end_s)
                np.testing.assert_array_equal(observed[0],result['observations'][slot])
                if method=='kang_ppo_adapted':expected=kang_reward(raw,active_agents=control_mask(signals))[0]
                else:expected=yang_reward(2*np.pi*(control_signals(signals)['frequency']-60),adjacency,
                     parameters-single.baseline,control_mask(signals))[0].astype(np.float32)
                np.testing.assert_array_equal(np.asarray(expected,dtype=np.float32),result['rewards'][slot])
                np.testing.assert_array_equal(control_mask(before[slot])[0],result['active_agents'][slot])
                np.testing.assert_array_equal(control_mask(signals)[0],result['next_active_agents'][slot])
                before[slot]=signals
        assert result['terminated'].all()
    finally:
        batch.close()
        for single in singles:single.close()
