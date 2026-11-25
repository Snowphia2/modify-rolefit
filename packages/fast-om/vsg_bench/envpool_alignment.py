"""Whole-suite EnvPool versus reference trace alignment, preserving failed cases."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .suite import Suite
from .validate import compare


def align(suite: Suite, reference: Path, candidate: Path, output: Path,
          frequency_hz: float=1e-8, angle_rad: float=2e-7, contact_s: float=1e-10) -> dict:
    output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for spec in suite.scenarios:
        a,b=reference/spec.scenario_id,candidate/spec.scenario_id
        try:
            gate=compare(a,b,output/(spec.scenario_id+'.json'),frequency_hz,angle_rad*180/np.pi,contact_s)
            with np.load(a/'signals.npz') as left,np.load(b/'signals.npz') as right:
                if not np.allclose(left['time'],right['time'],rtol=0,atol=1e-9):
                    raise ValueError('Decision sample grid differs')
                exact_keys=['active_agents','fault_active','control_source_indices','applied_parameters']
                exact={key:np.array_equal(left[key],right[key]) for key in exact_keys}
                errors={key:float(np.abs(left[key]-right[key]).max()) for key in
                        ['power','voltage','source_current_rms_a','source_current_peak_a']}
            metrics_a=json.loads((a/'result.json').read_text());metrics_b=json.loads((b/'result.json').read_text())
            changes={key:metrics_b[key]-metrics_a[key] for key in
                ['abnormal_time_s','frequency_ise_hz2_s']}
            gate_extra=all(exact.values()) and errors['power']<=.5 and errors['voltage']<=.002 and max(errors['source_current_rms_a'],errors['source_current_peak_a'])<=.002
            sha={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for folder in [a,b] for p in
                 [folder/'result.json',folder/'scenario.json',folder/'signals.npz']}
            rows.append(dict(scenario_id=spec.scenario_id,status='passed' if gate['passed'] and gate_extra else 'gate_failed',
                gate=gate,exact=exact,max_errors=errors,metric_changes=changes,artifact_sha256=sha))
        except Exception as error:
            rows.append(dict(scenario_id=spec.scenario_id,status='invalid',error_type=type(error).__name__,error=str(error)))
        (output/'progress.json').write_text(json.dumps(dict(cases=rows),indent=2,allow_nan=False))
    result=dict(suite_id=suite.suite_id,requested_cases=len(suite.scenarios),cases=rows,
        passed_cases=sum(row['status']=='passed' for row in rows),complete=len(rows)==len(suite.scenarios),
        passed=all(row['status']=='passed' for row in rows),
        scope='registered_controller_complete_recorded_decision_traces_EnvPool_vs_reference',
        gates=dict(frequency_hz=frequency_hz,relative_angle_rad=angle_rad,contact_s=contact_s,
                   power_w=.5,voltage_v=.002,current_a=.002),
        exclusions=['unobserved_EMT_peaks','unregistered_learned_action_envelopes','training_throughput'])
    (output/'alignment_report.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('suite',type=Path);parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--candidate',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=align(Suite.read(args.suite),args.reference,args.candidate,args.output)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
    if not result['passed']: raise SystemExit(1)

if __name__=='__main__': main()
