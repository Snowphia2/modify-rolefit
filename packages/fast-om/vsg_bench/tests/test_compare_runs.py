import hashlib,json
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from vsg_bench.compare_runs import compare_runs
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec


def make_run(root,specs,fail=False,invalid=False):
    root.mkdir()
    (root/'suite.json').write_text(json.dumps(dict(suite_id='test',split='test',scenarios=[s.to_dict() for s in specs])))
    for index,spec in enumerate(specs):
        folder=root/spec.scenario_id;folder.mkdir()
        (folder/'scenario.json').write_text(json.dumps(spec.to_dict()))
        if invalid and index==0:
            (folder/'invalid.json').write_text(json.dumps(dict(type='FloatingPointError',error='invalid circuit')))
            continue
        t=np.arange(3 if fail and index==0 else 5)*.01
        f=np.full((len(t),2),60.)
        theta=np.broadcast_to((120*np.pi*t)[:,None],f.shape).copy()
        if fail and index==0:theta[1:,0]+=7.
        np.savez_compressed(folder/'signals.npz',time=t,frequency=f,theta=theta,power=np.zeros_like(f))
        (folder/'result.json').write_text(json.dumps(dict(controller='fixed',backend='fixture',start_s=.01,
           first_slip_s=.01 if fail and index==0 else None,safety_pass=True,recovered=False)))
        key='openmodelica_vsg/ieee118/data/case118.m'
        target=folder/'source_snapshot'/key;target.parent.mkdir(parents=True)
        target.write_bytes(b'immutable case fixture')
        hashes={key:hashlib.sha256(target.read_bytes()).hexdigest()}
        for dynamic in ('openmodelica_vsg/ieee118/network.py','openmodelica_vsg/ieee118/plant.py',
                        'vsg_bench/events118.py','vsg_bench/backends.py'):
            source=folder/'source_snapshot'/dynamic;source.parent.mkdir(parents=True,exist_ok=True)
            source.write_bytes(b'qualified fixture dynamics')
            hashes[dynamic]=hashlib.sha256(source.read_bytes()).hexdigest()
        (folder/'provenance.json').write_text(json.dumps(dict(source_sha256=hashes)))


def specs():
    return tuple(ScenarioSpec('case'+str(i),'GRID118-A54',(EventSpec('load','load_z',59,.01,amplitude=i+1),),
                 TaskSpec(end_s=.04,confirmation_s=.01)) for i in range(2))


def test_paired_rescoring_retains_failure_and_uses_deadline_instead_of_short_run(tmp_path):
    source=specs();make_run(tmp_path/'baseline',source,fail=True);make_run(tmp_path/'candidate',source)
    report=compare_runs({'baseline':tmp_path/'baseline','candidate':tmp_path/'candidate'},tmp_path/'report','baseline',100,7)
    assert report['summaries']['baseline']['recovered_rate']==.5
    assert report['summaries']['candidate']['recovered_rate']==1.
    paired=report['paired_differences']['candidate']
    assert paired['restricted_time_delta_s']['mean']==pytest.approx(-.015)
    assert paired['recovery_rate_delta']['mean']==.5
    assert paired['comparison_qualified']
    assert (tmp_path/'report/cases.csv').exists()
    cases=json.loads((tmp_path/'report/cases.json').read_text())
    failed=next(r for r in cases if r['method']=='baseline' and r['scenario_id']=='case0')
    assert failed['reason']=='pole_slip' and failed['restricted_time_s']==pytest.approx(.03)
    assert failed['observed_end_s']==.02


def test_invalid_pairs_remain_visible_and_prevent_qualified_comparison(tmp_path):
    source=specs();make_run(tmp_path/'a',source,invalid=True);make_run(tmp_path/'b',source)
    report=compare_runs({'a':tmp_path/'a','b':tmp_path/'b'},tmp_path/'report','a',50)
    assert report['summaries']['a']['invalid_count']==1
    assert report['summaries']['a']['coverage_rate']==.5
    assert not report['paired_differences']['b']['comparison_qualified']
    assert report['paired_differences']['b']['invalid_pair_count']==1
    rows=json.loads((tmp_path/'report/cases.json').read_text())
    assert len(rows)==4 and any(r['status']=='invalid' for r in rows)


def test_matching_electrical_scenarios_cannot_hide_different_evaluation_protocol(tmp_path):
    source=specs();make_run(tmp_path/'a',source)
    altered=tuple(replace(s,task=replace(s.task,spread_hz=.02)) for s in source)
    make_run(tmp_path/'b',altered)
    with pytest.raises(ValueError,match='thresholds'):
        compare_runs({'a':tmp_path/'a','b':tmp_path/'b'},tmp_path/'bad','a',50)
    assert not (tmp_path/'bad').exists()


def test_dynamic_implementation_change_rejects_pair_even_with_same_case_data(tmp_path):
    source=specs();make_run(tmp_path/'a',source);make_run(tmp_path/'b',source)
    for spec in source:
        folder=tmp_path/'b'/spec.scenario_id
        key='vsg_bench/events118.py'
        file=folder/'source_snapshot'/key;file.write_bytes(b'changed dynamic rules')
        p=folder/'provenance.json';r=json.loads(p.read_text())
        r['source_sha256'][key]=hashlib.sha256(file.read_bytes()).hexdigest();p.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='dynamic implementation'):
        compare_runs({'a':tmp_path/'a','b':tmp_path/'b'},tmp_path/'report','a',50)
    assert not (tmp_path/'report').exists()
