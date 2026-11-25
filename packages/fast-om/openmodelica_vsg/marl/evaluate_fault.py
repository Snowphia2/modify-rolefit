"""Deterministic fault evaluation, including 100us precision rechecks."""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse
import json
from pathlib import Path
import torch
from .mappo import MAPPOPolicy
from .train_fault import evaluate
from .fault_env import FaultConfig

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path)
    p.add_argument('--durations',type=float,nargs='+');p.add_argument('--horizon',type=float);p.add_argument('--survival-only',action='store_true');
    p.add_argument('--h',type=float,default=.0001); p.add_argument('--label',default='fine_policy')
    p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    torch.set_num_threads(1); policy=None; config=None; durations=args.durations
    if args.checkpoint:
        checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        manifest_path=args.checkpoint.parent/'manifest.json'
        manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        settings=checkpoint.get('environment',manifest.get('environment',{}))
        if args.horizon is not None: settings['horizon_s']=args.horizon
        if args.survival_only: settings['survival_only']=True
        config=FaultConfig(**settings)
        if durations is None: durations=checkpoint.get('evaluation_durations')
        if durations is None and manifest.get('args',{}).get('ordered_curriculum'):durations=[0.,.3,.4,.5,.6]
        policy=MAPPOPolicy(checkpoint['obs_dim'],checkpoint['state_dim']); policy.load_state_dict(checkpoint['policy'])
    if config is None:config=FaultConfig(horizon_s=args.horizon or 20.,survival_only=args.survival_only)
    evaluate(policy,args.output,h=args.h,label=args.label,durations=durations,config=config)
if __name__=='__main__':main()
