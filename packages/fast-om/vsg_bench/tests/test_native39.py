import re
import numpy as np
import pandas as pd
from vsg_bench.native39 import generate_reference,score_reference
from vsg_bench.specs import ScenarioSpec,TaskSpec
from vsg_bench.controllers import FixedController
from vsg_bench.checkpoint_state import electrical_source_hashes


def test_original39_native_reference_controls_diagnostics_and_physics_sources():
    spec=ScenarioSpec('original39_structure','GRID39-A10',(),TaskSpec(end_s=.04,confirmation_s=.01),
        initialization='periodic_original39')
    original,_=generate_reference(spec)
    scaled,_=generate_reference(spec,FixedController(.5,1.5))
    for machine in re.findall(r'Controls\.Original control_(\d+)\(',original):
        for name,factor in [('M',.5),('D',1.5)]:
            pattern=rf'Controls\.Original control_{machine}\([^;]*?\b{name}=([0-9.eE+-]+)'
            assert float(re.search(pattern,scaled)[1])==float(re.search(pattern,original)[1])*factor
    assert 'output Real voltage[39]' in scaled
    assert 'branch_2772.i[1]' in scaled and 'fault_2725.closed[3]' in scaled
    assert 'when max(displacement)-min(displacement)' in scaled
    hashes=electrical_source_hashes('GRID39-A10')
    assert 'vsg_bench/load39_reduction.py' in hashes
    assert 'vsg_bench/native39.py' in hashes
    assert 'vsg_bench/grid33.py' not in hashes


def test_original39_native_scoring_censors_full_diagnostic_fixture(tmp_path):
    spec=ScenarioSpec('native39_scoring_fixture','GRID39-A10',(),TaskSpec(end_s=.04,confirmation_s=.01),
        initialization='periodic_original39')
    t=np.arange(5)*.01
    data={'time':t,'firstSlip':[-1,-1,-1,.025,.025],'faultActive':np.zeros(5)}
    for label,count,value in [('benchFrequency',10,60.),('benchTheta',10,0.),('benchPower',10,1e6),
        ('voltage',39,22000.),('sourceCurrentRms',10,1.),('sourceCurrentPeak',10,2.)]:
        for j in range(count):data[f'{label}[{j+1}]']=np.full(5,value)
    result=score_reference(spec,tmp_path,pd.DataFrame(data),'fixture_only_not_physical_model')
    assert not result['survived'] and result['first_slip_s']==.025
    assert result['termination_report']['evaluation_end_s']==.03
    with np.load(tmp_path/'signals.npz') as scored,np.load(tmp_path/'full_horizon_signals.npz') as full:
        assert scored['time'][-1]==.03 and full['time'][-1]==.04
