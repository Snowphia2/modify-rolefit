from pathlib import Path
import json
import numpy as np
import pytest
from vsg_bench.controllers import FixedController
from vsg_bench.qualify import case_worker,qualify,_source_compatible
from vsg_bench.specs import ScenarioSpec,TaskSpec
from vsg_bench.suite import Suite


def spec():
    return ScenarioSpec('synthetic_precision_gate','GRID33-K2',task=TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)


def artifact(s,path,controller,frequency_error=0.):
    path.mkdir()
    t=np.arange(5)*.01
    f=np.full((5,3),60.+frequency_error)
    np.savez_compressed(path/'signals.npz',time=t,frequency=f,theta=np.zeros_like(f),power=np.zeros_like(f),active_agents=np.ones_like(f,bool))
    (path/'scenario.json').write_text(json.dumps(s.to_dict()))
    result=dict(controller=vars(controller),survived=True,recovered=True)
    (path/'result.json').write_text(json.dumps(result))
    return result


def test_precision_ladder_retains_failed_gate_and_resumes_without_recomputing(tmp_path,monkeypatch):
    # Synthetic measured arrays test gate orchestration; this is not a circuit
    # qualification fixture or a claim about actual numerical convergence.
    from vsg_bench import native33
    calls=[]
    def native(s,p,c):
        calls.append('native');r=artifact(s,p,c);(p/'native.csv').write_text('synthetic');return r
    def fast(s,c,p,**kwargs):
        assert kwargs=={'electrical_backend':'envpool'}
        calls.append(s.integration_s);return artifact(s,p,c,20*s.integration_s)
    monkeypatch.setattr(native33,'run_native',native)
    monkeypatch.setattr('vsg_bench.qualify.evaluate',fast)
    kwargs=dict(ladder=(.0001,.000025),controller=FixedController(),frequency_hz=.001,angle_deg=.1,contact_time_s=.00011)
    r=case_worker(spec(),tmp_path/'case',**kwargs)
    assert r['status']=='qualified' and r['selected_scenario']['integration_s']==.000025
    assert [a['status'] for a in r['attempts']]==['gate_failed','passed']
    assert (tmp_path/'case/gate_0/gate.json').exists()
    assert case_worker(spec(),tmp_path/'case',resume=True,**kwargs)==r
    assert calls==['native',.0001,.000025]
    with pytest.raises(ValueError,match='contract changed'):
        case_worker(spec(),tmp_path/'case',resume=True,**dict(kwargs,frequency_hz=.01))
    raw=tmp_path/'case/fast_1/signals.npz';raw.write_bytes(raw.read_bytes()+b'tampered')
    r=case_worker(spec(),tmp_path/'case',resume=True,**kwargs)
    assert r['status']=='exhausted_precision_ladder' and r['attempts'][-1]['status']=='invalid'


def test_failed_reference_cannot_publish_a_qualified_integration_step(tmp_path,monkeypatch):
    from vsg_bench import native33
    def invalid(*args):raise RuntimeError('native build failure')
    monkeypatch.setattr(native33,'run_native',invalid)
    r=case_worker(spec(),tmp_path/'case',(.0001,.000025),FixedController(),.001,.1,.00011)
    assert r['status']=='native_invalid' and not r['attempts']
    assert 'selected_scenario' not in r


def test_qualification_rejects_overlapping_splits_and_bad_precision_before_output(tmp_path):
    s=spec();train=Suite('a','train',(s,));test=Suite('b','test',(s,))
    with pytest.raises(ValueError,match='overlap'):
        qualify((train,test),tmp_path/'overlap')
    with pytest.raises(ValueError,match='strictly decrease'):
        qualify((train,),tmp_path/'ladder',ladder=(.000025,.0001))
    assert not (tmp_path/'overlap').exists() and not (tmp_path/'ladder').exists()


def test_source_compatibility_allows_only_wind_map_registration_extension(tmp_path):
    old=tmp_path/'old.py';new=tmp_path/'new.py';changed=tmp_path/'changed.py'
    base=(
        'class S:\n'
        '    allowed = {"GRID39-A10", "WEAKGRID-Y8"}\n'
        '    def check(self):\n'
        '        return True\n'
    )
    extended=base.replace('"WEAKGRID-Y8"', '"GRID39-Y8", "WEAKGRID-Y8"')
    extended=extended.replace(
        '        return True\n',
        "        if self.map_id=='GRID39-Y8' and self.initialization!='wind39_declared_pll_prepared':\n"
        "            raise ValueError('GRID39-Y8 registration requires wind39_declared_pll_prepared initialization')\n"
        '        return True\n')
    old.write_text(base); new.write_text(extended); changed.write_text(base+'# electrical change\n')
    assert _source_compatible('specs.py',old,new)
    assert not _source_compatible('specs.py',old,changed)
    assert not _source_compatible('native39.py',old,new)


def test_reference_group_checks_ledger_coverage_controller_and_ambiguity(tmp_path):
    # Synthetic files verify evidence contracts only, without claiming a native
    # integration or backend precision result.
    from dataclasses import replace
    from vsg_bench.qualify import native_reference_index
    from vsg_bench.experiment import PhaseLedger
    group=(tmp_path/'upstream').resolve();group.mkdir()
    s=spec();controller=FixedController()
    (group/'qualification.json').write_text(json.dumps(dict(controller=vars(controller),suites=[dict(scenarios=[s.to_dict()])])))
    case=group/'suite_0/case_0';reference=case/'native'
    def phase():
        reference.mkdir(parents=True);(reference/'build').mkdir()
        for name in ('scenario.json','native.csv','result.json','native.log','build/Network.mo','build/build.log'):
            (reference/name).write_text('synthetic_evidence_contract_fixture')
        row=dict(native_artifact=str(reference));(case/'case_record.json').write_text(json.dumps(row));return row
    PhaseLedger(group).run('suite_0/case_0',case,phase,('case_record.json',))
    index,registration=native_reference_index((group,),[s],controller)
    assert index[s.digest]==reference and registration[0]['inputs_sha256']['native.csv']
    with pytest.raises(ValueError,match='cover all'):
        native_reference_index((group,),[replace(s,scenario_id='missing')],controller)
    with pytest.raises(ValueError,match='ambiguous'):
        native_reference_index((group,group),[s],controller)
    with pytest.raises(ValueError,match='controller'):
        native_reference_index((group,),[s],FixedController(2,1))
    (reference/'native.csv').write_text('changed_fixture')
    with pytest.raises(ValueError,match='artifact changed'):
        native_reference_index((group,),[s],controller)
    (group/'ledger.json').write_text('{}')
    before=(reference/'native.csv').read_bytes()
    with pytest.raises(ValueError,match='completed upstream'):
        native_reference_index((group,),[s],controller)
    assert case.exists() and (reference/'native.csv').read_bytes()==before
    assert not (group/'interrupted').exists()
