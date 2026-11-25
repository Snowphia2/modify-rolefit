"""Evaluate any frozen MAPPO checkpoint without collecting training updates."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse,json
from pathlib import Path
import torch
from .mappo import MAPPOPolicy
from .train import evaluate

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--integration-dt',type=float,default=.001)
    args=p.parse_args();torch.set_num_threads(1)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    policy=MAPPOPolicy(checkpoint['obs_dim'],checkpoint['state_dim'])
    policy.load_state_dict(checkpoint['policy']);policy.eval()
    label=f"step_{checkpoint['joint_steps']}"
    result=evaluate(policy,args.output,args.integration_dt,.01,label)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
