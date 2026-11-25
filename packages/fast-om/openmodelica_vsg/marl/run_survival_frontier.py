"""Continue uniform-duration learning until three budget additions fail a band.

Every promotion requires full 100us validation of the current 0.01s grid and
previously learned durations. Numerical/process failure is an error, not a
failed-learning round. The state journal supports safe restart between jobs.
"""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from .build_fault import ROOT,MODEL
from .train import dump
from .train_fault import duration_grid

MODULE=Path(__file__).parent

def completed(folder):
    path=folder/'manifest.json'
    return path.exists() and json.loads(path.read_text()).get('status')=='completed'

def command(args,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as stream:
        result=subprocess.run([sys.executable,'-m',*args],stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'Job failed with code {result.returncode}: {log}')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--validation',type=Path,default=ROOT/'results/marl_fault/survival_validation/h0.001.json')
    args=parser.parse_args();args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True);statepath=args.output/'frontier.json'
    if statepath.exists():state=json.loads(statepath.read_text())
    else:
        state=dict(status='running',checkpoint=str(args.checkpoint.resolve()),source_checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   band_low=.6,band_high=.7,round_index=0,rounds=[],promotions=[],budget_additions=[600000,1200000,2400000],
                   stop_rule='Three additional budgets fail full 100us current/retention grid in the same band',started_epoch=time.time())
        dump(statepath,state)
    if state['status']=='complete':print('Frontier already complete',flush=True);return
    try:
        while True:
            low,high=state['band_low'],state['band_high'];index=state['round_index']
            budget=state['budget_additions'][index]
            n_minibatch=state.get('n_minibatch')
            suffix=f'_nminibatch{n_minibatch}' if n_minibatch is not None else ''
            folder=args.output/f'band_{low:.2f}_{high:.2f}_addition{index+1}{suffix}'
            current_checkpoint=Path(state['checkpoint'])
            if not completed(folder):
                if (folder/'manifest.json').exists():raise RuntimeError(f'Incomplete run requires inspection: {folder}')
                train_args=['openmodelica_vsg.marl.train_fault','--total-steps',str(budget),'--num-envs','24',
                            '--duration-range',str(low),str(high),'--eval-grid',str(low),str(high),'.01',
                            '--retention-durations','.3','.4','.5',*map(str,duration_grid(.6,low,.01)),
                            '--survival-only','--horizon','30','--evaluation-every','8','--skip-comparators','--stop-on-grid-pass',
                            '--resume',str(current_checkpoint),'--validation',str(args.validation.resolve()),'--output',str(folder)]
                if n_minibatch is not None:train_args+=['--n-minibatch',str(n_minibatch)]
                print(json.dumps(dict(event='training_start',low=low,high=high,addition=index+1,budget=budget,folder=str(folder))),flush=True)
                command(train_args,args.output/f'{folder.name}.log')
            snapshot=folder/'source_snapshot';snapshot.mkdir(exist_ok=True)
            for path in MODULE.glob('*.py'):(snapshot/path.name).write_bytes(path.read_bytes())
            model=snapshot/'VSG39';model.mkdir(exist_ok=True)
            for name in ('Network.mo','Components.mo','Controls.mo'):(model/name).write_bytes((MODEL/name).read_bytes())
            dump(snapshot/'hashes.json',{str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob('*') if p.is_file() and p.name!='hashes.json'})
            finepath=folder/'fine/fine_policy.json'
            if not finepath.exists():
                print(json.dumps(dict(event='fine_evaluation_start',folder=str(folder))),flush=True)
                command(['openmodelica_vsg.marl.evaluate_fault','--checkpoint',str(folder/'checkpoint.pt'),'--h','.0001','--output',str(folder/'fine')],args.output/f'{folder.name}_fine.log')
            fine=json.loads(finepath.read_text());passed=all(row['success'] for row in fine['scenarios'])
            manifest=json.loads((folder/'manifest.json').read_text())
            record=dict(band_low=low,band_high=high,addition=index+1,requested_steps=budget,actual_steps=manifest['joint_steps'],
                        n_minibatch=n_minibatch or 24,
                        folder=str(folder),fine_full_pass=passed,failed_durations=[row['duration_s'] for row in fine['scenarios'] if not row['success']],
                        checkpoint_sha256=hashlib.sha256((folder/'checkpoint.pt').read_bytes()).hexdigest())
            state['rounds'].append(record);state['checkpoint']=str(folder/'checkpoint.pt')
            print(json.dumps(dict(event='round_complete',**record)),flush=True)
            if passed:
                state['promotions'].append(dict(low=low,high=high,folder=str(folder),checkpoint=state['checkpoint']))
                state['band_low']=high;state['band_high']=round(high+.1,2);state['round_index']=0
                dump(statepath,state);continue
            if index<2:
                state['round_index']=index+1;dump(statepath,state);continue
            state.update(status='reporting',stop_reason='three_additional_budgets_failed_full_band',finished_training_epoch=time.time())
            dump(statepath,state)
            all_grid=sorted(set([0.,.3,.4,.5]+duration_grid(.6,high,.01)))
            for name,checkpoint in [('baseline',None),('final',Path(state['checkpoint']))]:
                report_folder=args.output/f'final_{name}'
                path=report_folder/f'{name}.json'
                if not path.exists():
                    evaluation=['openmodelica_vsg.marl.evaluate_fault','--h','.0001','--label',name,'--horizon','30','--survival-only','--durations',*map(str,all_grid),'--output',str(report_folder)]
                    if checkpoint:evaluation+=['--checkpoint',str(checkpoint)]
                    command(evaluation,args.output/f'final_{name}.log')
            command(['openmodelica_vsg.marl.report_survival_frontier','--root',str(args.output)],args.output/'report.log')
            state.update(status='complete',finished_epoch=time.time(),report=str(ROOT/'reports/survival_frontier_results.md'))
            dump(statepath,state);print(json.dumps(dict(event='frontier_complete',report=state['report'])),flush=True);return
    except Exception as error:
        state.update(status='error',error=str(error));dump(statepath,state);raise
if __name__=='__main__':main()
