"""Compare fixed-parameter hybrid backend against corrected native fault CSV."""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .fault_plant import FaultPlant
from .build_fault import OUT,ROOT

def fingerprints():
    paths=[OUT/'manifest.json']+[Path(__file__).with_name(n) for n in ('fault_plant.py','plant.py','fault_env.py')]
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--h',type=float,default=.001)
    parser.add_argument('--output',type=Path,default=ROOT/'results/marl_fault/validation')
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    plant=FaultPlant(1,h=args.h); data=[plant.observe()]; start=time.perf_counter()
    for _ in range(2000):data.append(plant.step(plant.baseline_M[None],plant.baseline_D[None]))
    arrays={k:np.stack([r[k][0] for r in data]) for k in data[0]}
    np.savez_compressed(args.output/f'baseline_h{args.h}.npz',**arrays)
    run=json.loads((ROOT/'build/network_F0_20_mask_corrected_20261009/run.json').read_text())
    path=Path(run['result_csv']); ids=plant.machine_ids
    cols=['time']+[f'control_{sid}.{key}' for key in ('omega','theta') for sid in ids]+[f'fault_2725.actualOpenTime[{i}]' for i in (1,2,3)]
    frame=pd.read_csv(path,usecols=cols).drop_duplicates('time',keep='last')
    t=arrays['time']; ref_f=np.stack([np.interp(t,frame.time,frame[f'control_{sid}.omega'])/(2*np.pi) for sid in ids],axis=1)
    ref_theta=np.stack([np.interp(t,frame.time,frame[f'control_{sid}.theta']) for sid in ids],axis=1)
    ferror=np.abs(arrays['frequency']-ref_f)
    aerror=np.abs((arrays['theta']-arrays['theta'][:,:1])-(ref_theta-ref_theta[:,:1]))*180/np.pi
    # Gate through first physical failure. Beyond slipping trajectories, phase
    # divergence is reported separately and cannot validate controlled recovery.
    prefail=t<=11.15
    opening_ref=[float(frame[f'fault_2725.actualOpenTime[{i}]'].iloc[-1]) for i in (1,2,3)]
    displacement=ref_theta-ref_theta[0]
    slip_indices=np.flatnonzero(np.ptp(displacement,axis=1)>=2*np.pi)
    native_slip=float(t[slip_indices[0]]) if len(slip_indices) else None
    metrics={'frequency_max_hz_before_failure':float(ferror[prefail].max()),
             'angle_max_deg_before_failure':float(aerror[prefail].max()),
             'frequency_max_hz_full':float(ferror.max()),'angle_max_deg_full':float(aerror.max()),
             'actual_open_s':plant.actual_open[0].tolist(),
             'opening_error_s':float(np.max(abs(plant.actual_open[0]-opening_ref))),
             'first_slip_s':float(plant.first_slip[0]),'native_first_slip_s_same_reference':native_slip}
    gate=metrics['frequency_max_hz_before_failure']<.03 and metrics['angle_max_deg_before_failure']<2 and metrics['opening_error_s']<.001 and native_slip is not None and abs(metrics['first_slip_s']-native_slip)<.02
    result=dict(gate_pass=bool(gate),h_s=args.h,decision_dt=.01,metrics=metrics,source_hashes=fingerprints(),
                native_csv=str(path),native_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),wall_s=time.perf_counter()-start,
                limitation='Gate covers baseline through physical failure; recovered controlled trajectories require separate native replay.')
    (args.output/f'h{args.h}.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
