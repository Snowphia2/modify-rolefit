"""Independent random-initialized EnvPool wide and band-curriculum runs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from .build_fault import ROOT
from .train import dump
from .train_fault import duration_grid


def run(module,params,log):
    with log.open('w') as stream:
        subprocess.run([sys.executable,'-m',module,*params],stdout=stream,stderr=subprocess.STDOUT,check=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['wide','curriculum'],required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True);journal=root/'experiment.json'
    if journal.exists():raise FileExistsError('Existing experiment requires inspection')
    state=dict(status='running',mode=args.mode,initialization='random actor with zero final mean head; fresh Adam',
               gae_lambda=.995,initial_log_std=-2,n_minibatch=1,num_envs=64,rollout_steps=192,
               threads=16,rounds=[],started_epoch=time.time(),checkpoint=None)
    dump(journal,state);low=0.;high=1.2 if args.mode=='wide' else .6;failures=0
    try:
        while True:
            index=len(state['rounds']);folder=root/f'stage{index}_{low:.2f}_{high:.2f}'
            budget=5000000 if args.mode=='wide' else 1000000
            state.update(current_folder=str(folder),range=[low,high],budget=budget);dump(journal,state)
            params=['--envpool','--envpool-threads','16','--num-envs','64','--rollout-steps','192',
                '--n-minibatch','1','--total-steps',str(budget),'--duration-range',str(low),str(high),
                '--eval-grid','.01',str(high),'.01','--survival-only','--horizon','30',
                '--evaluation-every','80','--skip-comparators','--initial-log-std','-2',
                '--validation',str(ROOT/'results/marl_fault/survival_validation/h0.001.json'),'--output',str(folder)]
            if state['checkpoint']:params+=['--resume',state['checkpoint']]
            run('openmodelica_vsg.marl.train_fault',params,root/f'{folder.name}.log')
            state.update(status='fine_evaluation');dump(journal,state)
            # Audit both final and the best coarse-grid checkpoint. This preserves
            # regressions rather than selecting individual weights for each point.
            assessments=[]
            for name in ['checkpoint','best']:
                checkpoint=folder/f'{name}.pt'
                if not checkpoint.exists():continue
                target=folder/f'fine_{name}'
                run('openmodelica_vsg.marl.evaluate_fault',['--checkpoint',str(checkpoint),'--h','.0001','--output',str(target)],root/f'{folder.name}_{name}_fine.log')
                result=json.loads((target/'fine_policy.json').read_text())
                frontier=0.
                for row in result['scenarios']:
                    if not row['success']:break
                    frontier=row['duration_s']
                assessments.append(dict(checkpoint=str(checkpoint),frontier=frontier,
                    full_pass=all(row['success'] for row in result['scenarios']),result=str(target/'fine_policy.json')))
            selected=max(assessments,key=lambda r:r['frontier'])
            metadata=json.loads((folder/'manifest.json').read_text())
            state['rounds'].append(dict(low=low,high=high,actual_steps=metadata['joint_steps'],assessments=assessments,selected=selected))
            state['checkpoint']=selected['checkpoint']
            if args.mode=='wide':state.update(status='complete',finished_epoch=time.time());dump(journal,state);return
            if selected['full_pass']:low=high;high=round(high+.1,2);failures=0
            else:failures+=1
            if failures>=3:
                state.update(status='complete',stop_reason='three_1M_budgets_failed_same_band',finished_epoch=time.time());dump(journal,state);return
            state.update(status='running');dump(journal,state)
    except Exception as error:
        state.update(status='error',error=str(error));dump(journal,state);raise


if __name__=='__main__':main()
