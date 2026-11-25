"""Inspect original fixed M/D and a checkpoint at a requested fault duration."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from .fault_plant import FaultPlant
from .fault_env import FaultEnv,FaultConfig,recovery_metrics,recovered
from .mappo import MAPPOPolicy
from .build_fault import ROOT
from .validate_fault import fingerprints

def summarize(arrays,slip,opening):
    cfg=FaultConfig(); t=arrays['time']; width=201
    windows={str(end):recovery_metrics(arrays['frequency'][(t>=end-2-1e-7)&(t<=end+1e-7)],arrays['theta'][(t>=end-2-1e-7)&(t<=end+1e-7)])
             for end in (20.,30.,40.) if t[-1]>=end-1e-7}
    clear=max(opening); last_bad=None
    for end in range(width,len(t)+1):
        if t[end-width]<clear:continue
        if not recovered(recovery_metrics(arrays['frequency'][end-width:end],arrays['theta'][end-width:end]),cfg):last_bad=end
    recovery=None
    if recovered(next(reversed(windows.values())),cfg):
        k=max(width,last_bad+1 if last_bad is not None else np.searchsorted(t,clear)+width)
        if k<=len(t):recovery=float(t[k-1])
    return dict(first_slip_s=float(slip) if slip>=0 else None,actual_open_s=list(map(float,opening)),
                windows=windows,passes_at={end:bool(slip<0 and recovered(metrics,cfg)) for end,metrics in windows.items()},
                recovery_window_end_s=recovery,frequency_peak_to_peak_last2_hz=np.ptp(arrays['frequency'][-width:],axis=0).tolist())

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--duration',type=float,default=.5)
    parser.add_argument('--h',type=float,default=.0001);parser.add_argument('--stop',type=float,default=40.)
    parser.add_argument('--checkpoint',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);plant=FaultPlant(2 if args.checkpoint else 1,h=args.h)
    env=FaultEnv(plant,FaultConfig(horizon_s=args.stop));obs,state=env.reset(durations=args.duration)
    policy=None
    if args.checkpoint:
        ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        policy=MAPPOPolicy(ck['obs_dim'],ck['state_dim']);policy.load_state_dict(ck['policy'])
    labels=['baseline','policy'] if policy else ['baseline'];rows=[[] for _ in labels]
    start=time.perf_counter()
    for step in range(round(args.stop/.01)):
        actions=np.zeros((plant.n_envs,10,2))
        if policy:
            # This checkpoint was trained for a 20s deadline. Evaluate it only
            # through that deadline; baseline continues to inspect slow decay.
            if step<2000:
                policy_obs=obs[1:].copy()
                policy_obs[:,:,9]=1-plant.time[1]/20.
                policy_obs[:,:,10]=plant.time[1]/20.
                policy_state=policy_obs[:,:,:11].reshape(1,-1).copy()
                actions[1]=policy.act(torch.from_numpy(policy_obs),torch.from_numpy(policy_state),True)[0].numpy()[0]
        obs,state,_,_,_,info=env.step(actions)
        if info['invalid_transition'].any():raise RuntimeError('Invalid numerical state')
        for i,label in enumerate(labels):
            if label=='policy' and step>=2000:continue
            rows[i].append({k:v[i].copy() for k,v in env.state.items()}|dict(M=env.M[i].copy(),D=env.D[i].copy()))
    summaries={}
    for i,label in enumerate(labels):
        arrays={k:np.array([row[k] for row in rows[i]]) for k in rows[i][0]}
        path=args.output/f'{label}.npz'
        if path.exists():raise FileExistsError(path)
        np.savez_compressed(path,**arrays)
        if label=='policy':
            displacement=arrays['theta']-arrays['theta'][0]
            ix=np.flatnonzero(np.ptp(displacement,axis=1)>=2*np.pi)
            slip=arrays['time'][ix[0]] if len(ix) else -1
        else:slip=plant.first_slip[i]
        summaries[label]=summarize(arrays,slip,plant.actual_open[i])
    result=dict(duration_s=args.duration,fault_on_s=10.,fault_off_command_s=10+args.duration,h_s=args.h,decision_dt=.01,
                baseline_M=plant.baseline_M.tolist(),baseline_D=plant.baseline_D.tolist(),source_hashes=fingerprints(),
                checkpoint=str(args.checkpoint) if args.checkpoint else None,wall_s=time.perf_counter()-start,results=summaries)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
