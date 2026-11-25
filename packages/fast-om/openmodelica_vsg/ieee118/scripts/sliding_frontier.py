"""Finish the pending fine evaluation, then train 0.02s windows at 0.01s increments."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch
from openmodelica_vsg.ieee118.network import ROOT, dump
from openmodelica_vsg.ieee118.train import duration_grid
from openmodelica_vsg.ieee118.validate import fingerprints

BUDGETS=[600000,600000,1200000,2400000]


def window(center):
    return round(center-.01,2), round(center+.01,2)


def run(module, arguments, log):
    with log.open('w') as stream:
        process=subprocess.run([sys.executable,'-m',module,*map(str,arguments)],stdout=stream,stderr=subprocess.STDOUT)
    if process.returncode: raise RuntimeError(f'Job exited {process.returncode}: {log}')


def report(output,state):
    lines=['# IEEE118 单minibatch窄窗口课程','',
           '　　每个PPO epoch使用完整rollout作为一个minibatch。24环境、512帧对应12288个联合转移，每次更新保留4个epoch；KL提前停止继续生效。中心从1.02秒开始，每次增加0.01秒，训练范围为中心前后0.01秒，按100 μs时钟均匀采样。', '',
           '　　每个窗口采用0.01秒网格与历史通过点进行确定性评估，全过程100 μs复测通过后推进。首预算60万步，失败后追加60万、120万、240万步，三轮追加仍失败则结束。', '',
           '　　当前状态：'+state['status']+'。当前中心：'+str(state['center'])+'秒。', '',
           '| 中心秒 | 轮次 | 新增联合步 | 精细评估通过 | 失败时长秒 |','|---:|---:|---:|---|---|']
    for r in state['rounds']:lines.append(f"| {r['center']:.2f} | {r['round_index']} | {r['steps']} | {r['fine_pass']} | {r['failed_durations']} |")
    (output/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--previous',type=Path,required=True);parser.add_argument('--pending-stage',type=Path,required=True)
    parser.add_argument('--previous-pid',type=int,required=True);parser.add_argument('--evaluation-pid',type=int,required=True)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    journal=output/'frontier.json'
    if journal.exists():raise RuntimeError('Existing sliding curriculum requires inspection before restart')
    state=dict(status='waiting_for_current_fine',center=1.02,round_index=0,rounds=[],promotions=[],pid=os.getpid(),
               budgets=BUDGETS,num_minibatches=1,previous=str(args.previous),pending_stage=str(args.pending_stage),started_epoch=time.time())
    dump(journal,state);report(output,state)
    try:
        finepath=args.pending_stage/'fine/fine_policy.json'
        while not finepath.exists():
            try:os.kill(args.evaluation_pid,0)
            except ProcessLookupError:raise RuntimeError('Current fine evaluation exited without a completed report')
            process_state=Path(f'/proc/{args.evaluation_pid}/stat').read_text().split(') ',1)[1].split()[0]
            if process_state=='Z':raise RuntimeError('Current fine evaluation ended without a completed report')
            time.sleep(5)
        fine=json.loads(finepath.read_text())
        if not all(row['end_s']>0 for row in fine['scenarios']):raise RuntimeError('Invalid pending evaluation')
        old=json.loads((args.previous/'frontier.json').read_text())
        # Parent scheduler was suspended to prevent a new wide-band stage.
        os.kill(args.previous_pid,signal.SIGTERM);os.kill(args.previous_pid,signal.SIGCONT)
        old.update(status='superseded',stop_reason='User requested single-minibatch sliding-window curriculum after this round',
                   pending_stage_fine_result=str(finepath),superseded_epoch=time.time())
        dump(args.previous/'frontier.json',old)
        source=args.pending_stage/'checkpoint.pt';checkpoint=torch.load(source,map_location='cpu',weights_only=False)
        current=fingerprints();prior=checkpoint['source_hashes']
        changed=sorted(k for k in set(current)|set(prior) if current.get(k)!=prior.get(k))
        if changed!=['ieee118/train.py']:raise RuntimeError(f'Unexpected source changes in handoff: {changed}')
        gate=json.loads((ROOT/'results/validation/gate.json').read_text())
        if not gate['gate_pass'] or gate['source_hashes']!=current:raise RuntimeError('Current precision gate differs')
        checkpoint['source_hashes']=current
        migration=dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),changed_files=changed,
                       cumulative_joint_steps=checkpoint['cumulative_joint_steps'],source_fine_report=str(finepath),
                       source_fine_full_pass=all(r['success'] for r in fine['scenarios']),
                       scope='Only PPO minibatch scheduling changed; physical backend/task/MAPPO objective retained; optimizer inherited')
        checkpoint['migration']=migration;torch.save(checkpoint,output/'inherited_checkpoint.pt');dump(output/'migration.json',migration)
        snapshot=output/'source_snapshot';snapshot.mkdir(exist_ok=True)
        for path in ROOT.glob('*.py'):(snapshot/path.name).write_bytes(path.read_bytes())
        (snapshot/'sliding_frontier.py').write_bytes(Path(__file__).read_bytes())
        retained=sorted(set(r['duration_s'] for r in fine['scenarios'] if r['success']))
        state.update(status='running',checkpoint=str(output/'inherited_checkpoint.pt'),retention_durations=retained,source_hashes=current)
        dump(journal,state);report(output,state)
        while True:
            center,index=state['center'],state['round_index'];low,high=window(center)
            folder=output/f'center_{center:.2f}_round{index}'
            grid=sorted(set(state['retention_durations']+duration_grid(low,high)))
            print(json.dumps(dict(event='training_start',center=center,range=[low,high],round_index=index,budget=BUDGETS[index],num_minibatches=1)),flush=True)
            run('openmodelica_vsg.ieee118.train',['--output',folder,'--validation',ROOT/'results/validation/gate.json',
                '--duration-range',low,high,'--eval-durations',*grid,'--num-minibatches',1,
                '--total-steps',BUDGETS[index],'--resume',state['checkpoint']],output/f'{folder.name}.log')
            run('openmodelica_vsg.ieee118.evaluate',['--checkpoint',folder/'checkpoint.pt','--output',folder/'fine',
                '--h',.0001,'--label','fine_policy','--durations',*grid],output/f'{folder.name}_fine.log')
            fine=json.loads((folder/'fine/fine_policy.json').read_text());manifest=json.loads((folder/'manifest.json').read_text())
            passed=all(r['success'] for r in fine['scenarios'])
            record=dict(center=center,low=low,high=high,round_index=index,steps=manifest['joint_steps'],fine_pass=passed,
                        failed_durations=[r['duration_s'] for r in fine['scenarios'] if not r['success']],folder=str(folder))
            state['rounds'].append(record);state['checkpoint']=str(folder/'checkpoint.pt')
            if passed:
                state['promotions'].append(record);state['retention_durations']=grid
                state['center']=round(center+.01,2);state['round_index']=0
            elif index<3:state['round_index']=index+1
            else:state.update(status='complete',stop_reason='three_additional_budgets_failed',finished_epoch=time.time())
            dump(journal,state);report(output,state);print(json.dumps(record),flush=True)
            if state['status']=='complete':return
    except Exception as error:
        state.update(status='error',error=str(error));dump(journal,state);report(output,state);raise


if __name__=='__main__':main()
