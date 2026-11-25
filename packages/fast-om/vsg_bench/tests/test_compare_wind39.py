"""Synthetic protocol fixtures; electrical evidence comes from independent probes."""
import json
import numpy as np
import pytest
from vsg_bench.compare_wind39 import compare


def fixture(tmp_path):
    native=tmp_path/'native';candidate=tmp_path/'candidate'
    native.mkdir();candidate.mkdir()
    t=np.arange(3)*.001
    data=dict(time=t,frequency=np.full((3,10),60.),theta=np.zeros((3,10)),power=np.zeros((3,10)),
        voltage=np.full((3,39),22000.),windState=np.zeros((3,8,7)),
        windPower=np.zeros((3,8)),windReactive=np.zeros((3,8)),windFrequency=np.full((3,8),60.),
        windCurrentRms=np.zeros((3,8)),windCurrentPeak=np.zeros((3,8)))
    for p in [native,candidate]:np.savez(p/'signals.npz',**data)
    (native/'report.json').write_text(json.dumps(dict(integration_completed=True,horizon_s=.002,wind2_zero_injection_after_exit=True)))
    (native/'registration.json').write_text(json.dumps(dict(wind_exit_s=None)))
    (candidate/'report.json').write_text(json.dumps(dict(horizon_s=.002,wind_exit_s=None,integration_s=1e-5,snapshot_replay_identical=True,wind2_zero_injection_after_exit=True)))
    return native,candidate,data


def test_gate_keeps_physical_failure_despite_frequency_match(tmp_path):
    n,c,data=fixture(tmp_path);data['voltage'][1,4]+=2
    np.savez(c/'signals.npz',**data)
    result=compare(n,c,tmp_path/'comparison.json')
    assert not result['passed'] and result['errors']['frequency']==0
    assert result['errors']['voltage']==2 and result['artifact_sha256']
    with pytest.raises(FileExistsError):compare(n,c,tmp_path/'comparison.json')


def test_event_identity_and_nonfinite_reference_rejected(tmp_path):
    n,c,data=fixture(tmp_path)
    report=json.loads((c/'report.json').read_text());report['wind_exit_s']=.001
    (c/'report.json').write_text(json.dumps(report))
    with pytest.raises(ValueError,match='identical'):compare(n,c,tmp_path/'comparison.json')
    report['wind_exit_s']=None;(c/'report.json').write_text(json.dumps(report))
    data['windState'][1,0,1]=np.nan;np.savez(n/'signals.npz',**data)
    with pytest.raises(ValueError,match='finiteness'):compare(n,c,tmp_path/'comparison.json')
    assert not (tmp_path/'comparison.json').exists()


def test_clock_roundoff_is_recorded_but_misaligned_samples_rejected(tmp_path):
    n,c,data=fixture(tmp_path)
    data['time'][1]+=3e-12;np.savez(c/'signals.npz',**data)
    r=compare(n,c,tmp_path/'roundoff.json')
    assert r['passed'] and 0<r['clock_error_s']<r['clock_gate_s']
    data['time'][1]+=1e-6;np.savez(c/'signals.npz',**data)
    with pytest.raises(ValueError,match='clocks'):compare(n,c,tmp_path/'misaligned.json')


def test_fault_contact_mismatch_is_reported_even_with_matching_frequency(tmp_path):
    n,c,data=fixture(tmp_path)
    nr=json.loads((n/'report.json').read_text());cr=json.loads((c/'report.json').read_text())
    nr['actual_open_s']=[.0006,.0007,.0008];cr['actual_open_s']=[.0006,.0007,.0010]
    (n/'report.json').write_text(json.dumps(nr));(c/'report.json').write_text(json.dumps(cr))
    result=compare(n,c,tmp_path/'contacts.json')
    assert not result['passed'] and result['contact_status_equal']
    assert result['contact_error_s']>result['contact_gate_s']
