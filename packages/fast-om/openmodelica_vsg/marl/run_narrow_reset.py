"""One 600k-step curriculum reset on 0.77–0.80s, with retained policy/Adam."""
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
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .build_fault import ROOT
from .train import dump


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    status=output/'reset.json'
    if status.exists():raise FileExistsError('Reset already started; inspect its status before restarting')
    journal=dict(status='training',started_epoch=time.time(),checkpoint=str(args.checkpoint.resolve()),
                 checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                 reset='Curriculum budget, environment and RNG; retain policy and Adam',
                 duration_range=[.77,.8],budget=600000,n_minibatch=1)
    dump(status,journal)
    snapshot=output/'source_snapshot';snapshot.mkdir()
    for source in Path(__file__).parent.glob('*.py'):(snapshot/source.name).write_bytes(source.read_bytes())
    dump(snapshot/'hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.glob('*.py')})
    def run(module,params,log):
        with (output/log).open('w') as stream:
            subprocess.run([sys.executable,'-m',module,*params],stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        train=output/'training'
        retention=['.3','.4','.5']+[str(round(.6+i*.01,2)) for i in range(17)]
        run('openmodelica_vsg.marl.train_fault',[
            '--total-steps','600000','--num-envs','24','--rollout-steps','512','--n-minibatch','1',
            '--duration-range','.77','.8','--eval-grid','.77','.8','.01',
            '--retention-durations',*retention,'--survival-only','--horizon','30',
            '--evaluation-every','8','--skip-comparators','--stop-on-grid-pass',
            '--resume',str(args.checkpoint.resolve()),'--output',str(train),
            '--validation',str(ROOT/'results/marl_fault/survival_validation/h0.001.json')],'training.log')
        journal.update(status='fine_evaluation');dump(status,journal)
        run('openmodelica_vsg.marl.evaluate_fault',[
            '--checkpoint',str(train/'checkpoint.pt'),'--h','.0001','--output',str(output/'fine')],'fine.log')
        fine=json.loads((output/'fine/fine_policy.json').read_text())
        previous=ROOT/'results/marl_fault/survival_frontier_seed7'
        before=json.loads((previous/'final_final/final.json').read_text())
        baseline=json.loads((previous/'final_baseline/baseline.json').read_text())
        lookup=lambda result:{round(s['duration_s'],2):s for s in result['scenarios']}
        old,default=lookup(before),lookup(baseline)
        report=ROOT/'reports/survival_narrow_reset_0p77_0p80.md'
        assets=report.parent/'survival_narrow_reset_curves';assets.mkdir(exist_ok=True)
        table=['| 故障时长 | 默认参数 | reset 前 | reset 后 | reset 后失步时刻 |','|---|---|---|---|---|']
        figures=[]
        for row in fine['scenarios']:
            d=round(row['duration_s'],2)
            if d<.6:continue
            table.append(f"| {d:.2f} 秒 | {'存活' if default[d]['success'] else '失步'} | {'存活' if old[d]['success'] else '失步'} | {'存活' if row['success'] else '失步'} | {row['slip_s']} |")
            fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
            for label,path in [('Default',previous/'final_baseline'/f'baseline_duration{d}.npz'),
                               ('Before reset',previous/'final_final'/f'final_duration{d}.npz'),
                               ('After reset',output/'fine'/f'fine_policy_duration{d}.npz')]:
                with np.load(path) as a:
                    axes[0].plot(a['time'],a['frequency'][:,1],label=label)
                    axes[1].plot(a['time'],np.ptp(a['frequency'],axis=1),label=label)
                    axes[2].plot(a['time'],np.ptp(a['theta']-a['theta'][0],axis=1)*180/np.pi,label=label)
            for ax in axes:ax.grid(alpha=.2);ax.legend();ax.set_xlim(0,30);ax.axvspan(10,10+d,color='orange',alpha=.12)
            axes[0].set_ylabel('VSG2 frequency (Hz)');axes[0].set_title(f'Fault {d:.2f}s | full 100us physics')
            axes[1].set_ylabel('Pair frequency gap (Hz)');axes[2].set_ylabel('Pair displacement (deg)')
            axes[2].set_xlabel('Time (s)');axes[2].axhline(360,color='gray',ls='--')
            fig.tight_layout();image=assets/f'fault_{d:.2f}s.png';fig.savefig(image,dpi=150);plt.close(fig)
            figures.append(f'### {d:.2f} 秒\n\n![对照曲线](survival_narrow_reset_curves/{image.name})')
        manifest=json.loads((train/'manifest.json').read_text())
        report.write_text('# 0.77–0.80 秒单轮课程 reset\n\n'
            f"　　继承既有最终权重和 Adam 状态，重新初始化回合与随机采样。区间均匀采样 0.77–0.80 秒，预算 600000 联合步，实际训练 {manifest['joint_steps']} 步。完整 rollout 为 12288 条联合转移，n_minibatch=1。\n\n"
            +'\n'.join(table)+'\n\n　　双方为同一初态、故障位置和 30 秒期限，最终评估采用全过程 100 μs 积分。此为单种子续训结果，存活不等同于永久稳定。\n\n'
            +'\n\n'.join(figures)+'\n')
        journal.update(status='complete',finished_epoch=time.time(),actual_steps=manifest['joint_steps'],
                       passed=[s['duration_s'] for s in fine['scenarios'] if s['success']],
                       failed=[s['duration_s'] for s in fine['scenarios'] if not s['success']],report=str(report))
        dump(status,journal)
    except Exception as error:
        journal.update(status='error',error=str(error));dump(status,journal);raise


if __name__=='__main__':main()
