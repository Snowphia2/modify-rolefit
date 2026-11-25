import numpy as np
from dataclasses import replace
import pytest
import torch
from vsg_bench.events39 import EventPlant39
from vsg_bench.envpool39 import Native39Backend,source_slots
from vsg_bench.envpool_batch import NativeGridBatch
from vsg_bench.specs import ScenarioSpec,EventSpec,TaskSpec
from vsg_bench.native_events39 import model_source


def scenario(h=.0001):
    return ScenarioSpec('source39','GRID39-A10',(
        EventSpec('pulse','source_power',31,.0123,.0345,amplitude=25),
        EventSpec('repeat','source_power',31,.0256,amplitude=-10),
        EventSpec('other','source_power',32,.02,.06,amplitude=15),
        EventSpec('fault','three_phase_ground_fault',31,.04,.0523)),
        TaskSpec(end_s=.09,confirmation_s=.01),integration_s=h,initialization='periodic_original39')


@pytest.mark.parametrize('integration_s',[.0001,.000025])
def test_original39_source_events_exact_native_reference_and_restoration(tmp_path,integration_s):
    spec=replace(scenario(),integration_s=integration_s);native=Native39Backend(spec,2,2,model_dir=tmp_path)
    restored=Native39Backend(spec,2,2,model_dir=tmp_path);reference=EventPlant39(spec,2)
    try:
        native.reset();reference.reset(durations=.0123)
        rng=np.random.default_rng(3903)
        for tick in range(9):
            values=native.baseline[None]*np.exp(rng.uniform(-.1,.1,(2,10,2)))
            actual=native.advance(values);expected=reference.step(values[...,0],values[...,1])
            for key,atol in [('frequency',1e-8),('theta',1e-9),('power',.5),('voltage',.002)]:
                np.testing.assert_allclose(actual[key],expected[key],rtol=0,atol=atol)
            if tick==3:restored.restore_snapshot(native.electrical_snapshot())
            elif tick>3:
                continued=restored.advance(values)
                for key in actual:np.testing.assert_array_equal(actual[key],continued[key])
        logs=native.event_log()
        assert {(row['event_id'],round(row['time_s'],4),row['active']) for row in logs if 'time_s' in row}=={
            ('pulse',.0123,True),('pulse',.0345,False),('repeat',.0256,True),('other',.02,True),('other',.06,False)}
        assert native.plant.active_events=={'repeat'}
        assert source_slots()[31]==1 and 39 not in source_slots()
    finally:native.close();restored.close()


def test39_variable_width_power_stage_batch_model_switch_and_snapshot(tmp_path):
    spec=scenario();steady=ScenarioSpec('steady39','GRID39-A10',(),spec.task,integration_s=.0001,initialization='periodic_original39')
    pool=NativeGridBatch((spec,steady),2,2,model_dir=tmp_path)
    try:
        for _ in range(3):pool.advance(np.stack([v.baseline for v in pool.views]))
        saved=pool.snapshot();assert pool.signals[0]['time'][0]>.02
        assert pool.views[0].plant.active_events=={'pulse','repeat','other'}
        pool.reset([1],[0]);assert torch.equal(saved['slots'][0],pool.snapshot()['slots'][0])
        pool.restore(saved);assert pool.views[0].plant.active_events=={'pulse','repeat','other'}
        assert pool.views[1].plant.active_events==set()
    finally:pool.close()


def test_native_original39_command_expressions_preserve_simultaneous_fault_and_source_mapping():
    source,point=model_source(scenario())
    assert 'parameter Boolean enableFault = true;' in source
    assert 'control_2336(' in source and 'then 25000000 else 0' in source
    assert 'then -10000000 else 0' in source and 'then 15000000 else 0' in source
    assert source.count('initial equation')==1 and point.frequency_hz>60.05


def test39_coarse_base_step_keeps100us_command_clock_and_fine_reference_gate(tmp_path):
    coarse=Native39Backend(scenario(.001),model_dir=tmp_path)
    fine=Native39Backend(scenario(.0001),model_dir=tmp_path)
    try:
        coarse.reset();fine.reset()
        for _ in range(9):
            a=coarse.advance(coarse.baseline[None]);b=fine.advance(fine.baseline[None])
            assert np.max(abs(a['frequency']-b['frequency']))<.001
            relative=lambda values:values-values[:,:1]
            assert np.max(abs(relative(a['theta'])-relative(b['theta'])))*180/np.pi<.1
        a=[row for row in coarse.event_log() if 'time_s' in row]
        b=[row for row in fine.event_log() if 'time_s' in row]
        assert len(a)==len(b)==5
        for x,y in zip(a,b,strict=True):assert abs(x['time_s']-y['time_s'])<1e-10
    finally:coarse.close();fine.close()
