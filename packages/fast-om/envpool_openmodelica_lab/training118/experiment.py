"""Independent fixed-budget wide and curriculum IEEE118 EnvPool runs."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import torch
from .runtime import LAB,evaluate,fingerprints,dump,MAPPOPolicy
from .train import duration_grid


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['wide','curriculum'],required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'experiment.json').exists():raise FileExistsError('Existing experiment requires inspection')
    state=dict(status='running',mode=args.mode,checkpoint=None,rounds=[],pid=os.getpid(),started_epoch=time.time(),
        seed=7,gamma=.9995,gae_lambda=.995,initial_log_std=-2.,num_minibatches=1,
        num_envs=64,rollout_steps=192,threads=24,initialization='Fresh actor with zero mean output head; fresh Adam',
        recovery_task=True,source_hashes=fingerprints(),stop_rule='wide: exactly 5M; curriculum: three consecutive 1M rounds fail same band')
    dump(root/'experiment.json',state)
    snapshot=root/'source_snapshot';snapshot.mkdir()
    for p in (LAB/'training118').glob('*.py'):(snapshot/p.name).write_bytes(p.read_bytes())
    low,high=0.,1.5 if args.mode=='wide' else .8;failures=0
    try:
        while True:
            index=len(state['rounds']);folder=root/f'stage{index}_{low:.2f}_{high:.2f}'
            budget=5000000 if args.mode=='wide' else 1000000
            grid=duration_grid(0,high)
            state.update(status='training',current_folder=str(folder),duration_range=[low,high],requested_steps=budget)
            dump(root/'experiment.json',state)
            command=[sys.executable,'-m','envpool_openmodelica_lab.training118.train','--output',str(folder),
                '--num-envs','64','--rollout-steps','192','--threads','24','--num-minibatches','1',
                '--total-steps',str(budget),'--duration-range',str(low),str(high),
                '--evaluation-every','80','--eval-durations',*map(str,grid)]
            if state['checkpoint']:command.extend(['--resume',state['checkpoint']])
            with (root/f'{folder.name}.log').open('w') as log:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f'Training failed: {folder}')
            state['status']='fine_evaluation';dump(root/'experiment.json',state)
            torch.set_num_threads(4)
            checkpoint=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=False)
            if checkpoint['source_hashes']!=fingerprints():raise RuntimeError('Checkpoint source differs')
            policy=MAPPOPolicy(checkpoint['obs_dim'],checkpoint['state_dim'],checkpoint['n_agents'])
            policy.load_state_dict(checkpoint['policy']);policy.eval()
            fine=evaluate(policy,folder/'fine',grid,h=.0001,threads=24,label='fine_policy')
            manifest=json.loads((folder/'manifest.json').read_text())
            record=dict(low=low,high=high,actual_steps=manifest['joint_steps'],cumulative_joint_steps=manifest['cumulative_joint_steps'],
                fine_full_pass=fine['full_pass'],grid_frontier_s=fine['grid_frontier_s'],
                failed_durations=[r['duration_s'] for r in fine['scenarios'] if not r['success']],folder=str(folder))
            state['rounds'].append(record);state['checkpoint']=str(folder/'checkpoint.pt');print(json.dumps(record),flush=True)
            if args.mode=='wide':state.update(status='complete',finished_epoch=time.time());dump(root/'experiment.json',state);return
            if fine['full_pass']:low=high;high=round(high+.1,2);failures=0
            else:failures+=1
            if failures>=3:
                state.update(status='complete',stop_reason='three_1M_rounds_failed_same_band',finished_epoch=time.time());dump(root/'experiment.json',state);return
            state.update(status='running',consecutive_failures=failures);dump(root/'experiment.json',state)
    except Exception as error:
        state.update(status='error',error=str(error));dump(root/'experiment.json',state);raise


if __name__=='__main__':main()
