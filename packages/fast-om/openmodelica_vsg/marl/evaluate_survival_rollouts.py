"""Evaluate sampled actions from one frozen pure-survival checkpoint."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from .fault_plant import FaultPlant
from .fault_env import FaultEnv,FaultConfig
from .mappo import MAPPOPolicy
from .validate_fault import fingerprints

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--n',type=int,default=24)
    p.add_argument('--h',type=float,default=.001);p.add_argument('--duration',type=float,default=.6)
    p.add_argument('--seed',type=int,default=20261010);args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(1);torch.manual_seed(args.seed)
    ck=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    config=FaultConfig(**ck['environment'])
    if not config.survival_only:raise ValueError('This evaluator requires pure survival objective')
    policy=MAPPOPolicy(ck['obs_dim'],ck['state_dim']);policy.load_state_dict(ck['policy'])
    env=FaultEnv(FaultPlant(args.n,h=args.h),config);obs,state=env.reset(durations=args.duration)
    active=np.ones(args.n,dtype=bool);outcomes=[None]*args.n
    for _ in range(env.horizon):
        actions=policy.act(torch.from_numpy(obs),torch.from_numpy(state))[0].numpy()
        obs,state,_,term,trunc,info=env.step(actions)
        if info['invalid_transition'].any():raise RuntimeError('Invalid evaluation physics')
        for episode in info['episodes']:
            slot=episode['slot']
            if active[slot]:outcomes[slot]=episode;active[slot]=False
        if not active.any():break
        done=np.flatnonzero(term|trunc)
        if len(done):obs,state=env.reset(done,durations=args.duration)
    if active.any():raise RuntimeError('Incomplete evaluation')
    result=dict(duration_s=args.duration,h_s=args.h,episodes=args.n,seed=args.seed,
                checkpoint=str(args.checkpoint),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                survived=sum(e['success'] for e in outcomes),failed=sum(not e['success'] for e in outcomes),
                success_rate=sum(e['success'] for e in outcomes)/args.n,outcomes=outcomes,
                source_hashes=fingerprints(),scope='Frozen policy, sampled actions, fixed physical initial state and scenario; 1ms physics unless otherwise specified')
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='outcomes'}))
if __name__=='__main__':main()
