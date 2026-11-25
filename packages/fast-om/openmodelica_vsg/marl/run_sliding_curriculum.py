"""Advance target by 0.01s with a uniform target±0.01s training window."""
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
from .build_fault import ROOT
from .train import dump
from .train_fault import cumulative_training_steps, duration_grid


def sliding_window(target):
    return round(target-.01,2),round(target+.01,2)


def promotion_passes(result,target):
    required={0.,.3,.4,.5,*duration_grid(.6,target,.01)}
    rows={round(row['duration_s'],2):row for row in result['scenarios']}
    return all(d in rows and rows[d]['success'] for d in required)


def run(module,params,log):
    with log.open('w') as stream:
        subprocess.run([sys.executable,'-m',module,*params],stdout=stream,stderr=subprocess.STDOUT,check=True)


def report(root,state):
    """Compare the highest promoted checkpoint against the fixed baseline."""
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    best=max((row for row in state['rounds'] if row['promoted']),key=lambda row:row['target'],default=state['rounds'][-1])
    selected=Path(best['folder']);checkpoint=selected/'checkpoint.pt'
    policy_folder=root/'report_best_policy'
    durations=[0.,.3,.4,.5]+duration_grid(.6,round(state['target']+.01,2),.01)
    fingerprint=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    selection=dict(checkpoint=str(checkpoint),sha256=fingerprint,durations=durations)
    selection_path=policy_folder/'selection.json'
    if not selection_path.exists() or json.loads(selection_path.read_text())!=selection:
        run('openmodelica_vsg.marl.evaluate_fault',['--checkpoint',str(checkpoint),'--h','.0001',
            '--durations',*map(str,durations),'--output',str(policy_folder)],root/'report_best_policy.log')
        dump(selection_path,selection)
    fine=json.loads((policy_folder/'fine_policy.json').read_text())
    baseline=root/'baseline'
    if not (baseline/'baseline.json').exists() or [row['duration_s'] for row in json.loads((baseline/'baseline.json').read_text())['scenarios']]!=durations:
        run('openmodelica_vsg.marl.evaluate_fault',['--h','.0001','--label','baseline',
            '--horizon','30','--survival-only','--durations',*map(str,durations),'--output',str(baseline)],root/'baseline.log')
    default=json.loads((baseline/'baseline.json').read_text())
    default={round(row['duration_s'],2):row for row in default['scenarios']}
    destination=ROOT/'reports/survival_sliding_curriculum_results.md'
    assets=destination.parent/'survival_sliding_curriculum_curves';assets.mkdir(exist_ok=True)
    table=['| 故障时长 | 默认参数 | 最佳阶段策略 | 策略失步时刻 |','|---|---|---|---|'];figures=[]
    for row in fine['scenarios']:
        d=row['duration_s']
        if d<.6:continue
        table.append(f"| {d:.2f} 秒 | {'存活' if default[round(d,2)]['success'] else '失步'} | {'存活' if row['success'] else '失步'} | {row['slip_s']} |")
        fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
        for label,path in [('Default',baseline/f'baseline_duration{d}.npz'),
                           ('Best checkpoint',policy_folder/f'fine_policy_duration{d}.npz')]:
            with np.load(path) as a:
                axes[0].plot(a['time'],a['frequency'][:,1],label=label)
                axes[1].plot(a['time'],np.ptp(a['frequency'],axis=1),label=label)
                axes[2].plot(a['time'],np.ptp(a['theta']-a['theta'][0],axis=1)*180/np.pi,label=label)
        for ax in axes:ax.grid(alpha=.2);ax.legend();ax.set_xlim(0,30);ax.axvspan(10,10+d,color='orange',alpha=.12)
        axes[0].set_title(f'Fault {d:.2f}s | full 100us physics');axes[0].set_ylabel('VSG2 frequency (Hz)')
        axes[1].set_ylabel('Pair frequency gap (Hz)');axes[2].set_ylabel('Pair displacement (deg)')
        axes[2].set_xlabel('Time (s)');axes[2].axhline(360,color='gray',ls='--')
        fig.tight_layout();image=assets/f'fault_{d:.2f}s.png';fig.savefig(image,dpi=150);plt.close(fig)
        figures.append(f'### {d:.2f} 秒\n\n![默认参数对照](survival_sliding_curriculum_curves/{image.name})')
    rounds=['| 目标 | 采样区间 | 追加轮次 | 实际步数 | 精细复核未通过点 |','|---|---|---|---|---|']
    for row in state['rounds']:
        rounds.append(f"| {row['target']:.2f} | {row['window']} | {row['addition']} | {row['actual_steps']} | {row['failed_durations']} |")
    destination.write_text('# 滑动区间课程训练结果\n\n'
        f"　　起点为通过 0.79 秒的既有权重。目标每次增加 0.01 秒，在目标前后各 0.01 秒区间均匀采样。最终目标 {state['target']:.2f} 秒连续三轮追加预算未通过，按规则结束。\n\n"
        +f"　　本报告统一使用精细复核通过目标最高的阶段权重，目标为 {best['target']:.2f} 秒。checkpoint 为 `{checkpoint}`，SHA256 为 `{fingerprint}`。表格与全部曲线均来自该权重的独立全过程 100 μs 复测，不混用逐点最佳权重。\n\n"
        +'　　后续 0.97 秒阶段出现已学能力退化，最后一轮权重通过上限下降至 0.81 秒。逐轮未通过点仍列于下表；原最后一轮报告与曲线保存在 `survival_sliding_last_round_archive`，用于记录退化过程。\n\n'
        +'\n'.join(rounds)+'\n\n　　目标点及此前 0.01 秒网格全过程 100 μs 复核通过后推进；区间上端只作诊断。完整 rollout 为 12288 联合转移，n_minibatch=1，继承权重及 Adam 状态。追加预算依次为 60 万、120 万、240 万步，各轮重新初始化回合和随机采样。\n\n'
        +'\n'.join(table)+'\n\n　　双方采用同一初态和 30 秒期限。有限时域单种子存活不能证明永久稳定；三轮未通过不能证明不存在可行策略。\n\n'
        +'\n\n'.join(figures)+'\n')
    dump(destination.with_suffix('.json'),dict(state=state,selection=selection,selected_target=best['target'],policy=fine,baseline=list(default.values())))
    return str(destination)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True);journal=root/'sliding.json'
    if journal.exists():state=json.loads(journal.read_text())
    else:
        state=dict(status='running',checkpoint=str(args.checkpoint.resolve()),target=.8,addition=0,
                   rounds=[],budgets=[600000,1200000,2400000],n_minibatch=1,
                   initial_cumulative_joint_steps=cumulative_training_steps(args.checkpoint),started_epoch=time.time())
        dump(journal,state)
    if state['status']=='complete':return
    try:
        while True:
            target=state['target'];low,high=sliding_window(target);index=state['addition']
            folder=root/f'target_{target:.2f}_addition{index+1}'
            checkpoint=Path(state['checkpoint'])
            manifest=folder/'manifest.json'
            if not manifest.exists():
                params=['--total-steps',str(state['budgets'][index]),'--num-envs','24',
                    '--rollout-steps','512','--n-minibatch','1','--duration-range',str(low),str(high),
                    '--eval-grid',str(low),str(high),'.01','--retention-durations','.3','.4','.5',
                    *map(str,duration_grid(.6,round(target-.01,2),.01)),
                    '--survival-only','--horizon','30','--evaluation-every','8','--skip-comparators',
                    '--resume',str(checkpoint),'--output',str(folder),
                    '--validation',str(ROOT/'results/marl_fault/survival_validation/h0.001.json')]
                print(json.dumps(dict(event='training_start',target=target,window=[low,high],budget=state['budgets'][index])),flush=True)
                run('openmodelica_vsg.marl.train_fault',params,root/f'{folder.name}.log')
            metadata=json.loads(manifest.read_text())
            if metadata['status']!='completed':raise RuntimeError(f'Interrupted training requires inspection: {folder}')
            snapshot=folder/'source_snapshot';snapshot.mkdir(exist_ok=True)
            for source in Path(__file__).parent.glob('*.py'):(snapshot/source.name).write_bytes(source.read_bytes())
            dump(snapshot/'hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.glob('*.py')})
            finepath=folder/'fine/fine_policy.json'
            if not finepath.exists():run('openmodelica_vsg.marl.evaluate_fault',[
                '--checkpoint',str(folder/'checkpoint.pt'),'--h','.0001','--output',str(folder/'fine')],root/f'{folder.name}_fine.log')
            fine=json.loads(finepath.read_text());passed=promotion_passes(fine,target)
            record=dict(target=target,window=[low,high],addition=index+1,actual_steps=metadata['joint_steps'],
                        folder=str(folder),promoted=passed,failed_durations=[row['duration_s'] for row in fine['scenarios'] if not row['success']],
                        checkpoint_sha256=hashlib.sha256((folder/'checkpoint.pt').read_bytes()).hexdigest())
            state['rounds'].append(record);state['checkpoint']=str(folder/'checkpoint.pt')
            print(json.dumps(dict(event='round_complete',**record)),flush=True)
            if passed:state.update(target=round(target+.01,2),addition=0)
            elif index<2:state['addition']=index+1
            else:
                state.update(status='reporting',stop_reason='three_budgets_failed_target_or_retention');dump(journal,state)
                state.update(report=report(root,state),status='complete',finished_epoch=time.time());dump(journal,state);return
            dump(journal,state)
    except Exception as error:
        state.update(status='error',error=str(error));dump(journal,state);raise


if __name__=='__main__':main()
