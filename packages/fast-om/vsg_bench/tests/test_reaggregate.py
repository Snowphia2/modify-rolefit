from dataclasses import replace
import hashlib,json
from pathlib import Path
import numpy as np
import pytest
from vsg_bench.reaggregate import aggregate_artifacts
from vsg_bench.specs import ScenarioSpec,TaskSpec
from vsg_bench.suite import Suite


def fixture_artifact(root: Path, spec: ScenarioSpec):
    folder=root/spec.scenario_id
    folder.mkdir(parents=True)
    t=np.arange(5)*.01
    frequency=np.full((5,54),60.)
    theta=np.broadcast_to((120*np.pi*t)[:,None],frequency.shape).copy()
    np.savez_compressed(folder/'signals.npz',time=t,frequency=frequency,theta=theta,power=np.zeros_like(frequency))
    (folder/'scenario.json').write_text(json.dumps(spec.to_dict()))
    # Deliberately stale recovery label: raw-trace rescoring must be authoritative.
    (folder/'result.json').write_text(json.dumps(dict(controller='frozen',checkpoint_sha256='same',
        backend='existing_full_state_fast_adapter',first_slip_s=None,safety_pass=True,
        start_s=0.,recovered=False)))
    hashes={}
    for key in ('openmodelica_vsg/ieee118/network.py','openmodelica_vsg/ieee118/data/case118.m'):
        data=b'unit fixture immutable source'
        target=folder/'source_snapshot'/key
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(data)
        hashes[key]=hashlib.sha256(data).hexdigest()
    (folder/'provenance.json').write_text(json.dumps(dict(source_sha256=hashes)))
    return folder


def test_reaggregate_rescores_raw_trace_and_retains_source_references(tmp_path):
    spec=ScenarioSpec('one','GRID118-A54',task=TaskSpec(end_s=.04,confirmation_s=.01))
    folder=fixture_artifact(tmp_path/'runs',spec)
    report=aggregate_artifacts(Suite('probe','probe',(spec,)),(tmp_path/'runs',),tmp_path/'rescored')
    assert report['recovered_rate']==1.
    assert json.loads((folder/'result.json').read_text())['recovered'] is False
    rows=json.loads((tmp_path/'rescored/results.json').read_text())
    assert rows[0]['artifact']==str(folder.resolve())
    assert rows[0]['raw_signals_sha256']==hashlib.sha256((folder/'signals.npz').read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='exactly one artifact'):
        aggregate_artifacts(Suite('probe','probe',(spec,)),(tmp_path/'runs',tmp_path/'runs'),tmp_path/'ambiguous')


def test_reaggregate_rejects_tampered_source_snapshot_and_short_unfailed_run(tmp_path):
    spec=ScenarioSpec('one','GRID118-A54',task=TaskSpec(end_s=.04,confirmation_s=.01))
    folder=fixture_artifact(tmp_path/'runs',spec)
    source=folder/'source_snapshot/openmodelica_vsg/ieee118/network.py'
    source.write_bytes(b'changed source')
    with pytest.raises(ValueError,match='snapshot hash differs'):
        aggregate_artifacts(Suite('probe','probe',(spec,)),(tmp_path/'runs',),tmp_path/'tampered')
    source.write_bytes(b'unit fixture immutable source')
    with np.load(folder/'signals.npz') as data:arrays={k:v[:3] for k,v in data.items()}
    np.savez_compressed(folder/'signals.npz',**arrays)
    with pytest.raises(ValueError,match='Shortened artifact'):
        aggregate_artifacts(Suite('probe','probe',(spec,)),(tmp_path/'runs',),tmp_path/'short')
