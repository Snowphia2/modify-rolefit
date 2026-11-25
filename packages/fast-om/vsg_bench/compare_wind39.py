"""Strict recorded-trajectory gate for coupled wind39 prototype probes."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
from .experiment import digest,write_json

GATES={'frequency':.001,'theta':float(np.deg2rad(.1)),'power':10000.,'voltage':1.,
       'windPower':10000.,'windReactive':10000.,'windFrequency':.001,
       'windCurrentRms':.1,'windCurrentPeak':.1}
WIND_GATES=np.array([10.,1e-4,.01,.1,.1,.1,.1])
WIND_FIELDS=('pstate_w','angle_rad','integrator_rad_per_s','vd_v','vq_v','id_a','iq_a')


def canonical_events(rows):
    from .specs import EventSpec
    return [vars(EventSpec(**row)) for row in rows]


def compare(native: Path,candidate: Path,output: Path) -> dict:
    if output.exists():raise FileExistsError(output)
    nr=json.loads((native/'report.json').read_text());cr=json.loads((candidate/'report.json').read_text())
    registration=json.loads((native/'registration.json').read_text())
    if not nr['integration_completed'] or nr['horizon_s']!=cr['horizon_s'] or registration['wind_exit_s']!=cr['wind_exit_s'] or canonical_events(registration.get('events',[]))!=canonical_events(cr.get('events',[])):
        raise ValueError('Wind probes need identical horizon/event and complete reference')
    with np.load(native/'signals.npz') as n,np.load(candidate/'signals.npz') as c:
        if n['time'].shape!=c['time'].shape or not np.allclose(n['time'],c['time'],rtol=0,atol=1e-9):raise ValueError('Wind trajectory clocks differ')
        clock_error=float(abs(n['time']-c['time']).max())
        errors={}
        for key in [*GATES,'windState']:
            a,b=n[key],c[key]
            if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError('Wind trajectory shape/finiteness differs: '+key)
            if not np.allclose(a[0],b[0],rtol=1e-12,atol=1e-5):
                raise ValueError('Wind electrical/GFL initial state differs: '+key)
            if key!='windState':errors[key]=float(abs(a-b).max())
        wind_error=abs(n['windState']-c['windState']).max(axis=(0,1))
        native_open=np.asarray(nr.get('actual_open_s',[]));candidate_open=np.asarray(cr.get('actual_open_s',[]))
        if native_open.shape!=candidate_open.shape:raise ValueError('Wind fault contact count differs')
        contact_error=float(abs(native_open-candidate_open).max()) if len(native_open) else 0.
        contact_status_equal=bool(np.array_equal(native_open>=0,candidate_open>=0))
        far_fault_mismatches=0
        if registration.get('events'):
            if n['fault_active'].shape!=c['fault_active'].shape:raise ValueError('Wind fault-active shape differs')
            mismatched=n['time'][n['fault_active']!=c['fault_active']]
            boundaries=[e['on_s'] for e in registration['events'] if e['kind']=='three_phase_ground_fault']
            boundaries += [float(x) for x in [*native_open,*candidate_open] if x>=0]
            far_fault_mismatches=sum(not any(abs(t-b)<=.00011 for b in boundaries) for t in mismatched)
    passed=all(errors[key]<=GATES[key] for key in GATES) and bool(np.all(wind_error<=WIND_GATES)) and cr['snapshot_replay_identical'] and cr.get('wind2_zero_injection_after_exit',False) and nr.get('wind2_zero_injection_after_exit',False) and contact_status_equal and contact_error<=.00011 and far_fault_mismatches==0
    report=dict(passed=passed,contact_error_s=contact_error,contact_gate_s=.00011,contact_status_equal=contact_status_equal,far_fault_active_mismatches=far_fault_mismatches,errors=errors,gates=GATES,wind_errors=dict(zip(WIND_FIELDS,wind_error.tolist())),
        wind_gates=dict(zip(WIND_FIELDS,WIND_GATES.tolist())),snapshot_replay_identical=cr['snapshot_replay_identical'],
        reference=str(native.resolve()),candidate=str(candidate.resolve()),
        artifact_sha256={str(p.resolve()):digest(p) for folder in (native,candidate) for p in (folder/'signals.npz',folder/'report.json')},
        clock_error_s=clock_error,clock_gate_s=1e-9,
        horizon_s=cr['horizon_s'],candidate_step_s=cr['integration_s'],wind_exit_s=cr['wind_exit_s'],
        scope='recorded_coupled_wind_prototype_trace_not_formal_suite_or_arbitrary_actions')
    write_json(output,report);return report


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('native',type=Path);p.add_argument('candidate',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();result=compare(a.native,a.candidate,a.output);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
