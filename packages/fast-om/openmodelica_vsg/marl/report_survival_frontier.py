"""Per-0.01s default-versus-trained figures for the final frontier audit."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .build_fault import ROOT


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args();folder=args.root
    journal=json.loads((folder/'frontier.json').read_text())
    if journal.get('stop_reason')!='three_additional_budgets_failed_full_band':raise ValueError('Budget stopping criterion has not been met')
    baseline=json.loads((folder/'final_baseline/baseline.json').read_text());final=json.loads((folder/'final_final/final.json').read_text())
    report=ROOT/'reports/survival_frontier_results.md';assets=report.parent/'survival_frontier_curves';assets.mkdir(exist_ok=True)
    entries=[];figures=[]
    for b,f in zip(baseline['scenarios'],final['scenarios']):
        d=f['duration_s']
        if d<.6:continue
        assert b['duration_s']==d
        fig,axes=plt.subplots(5,1,figsize=(12,16),sharex=True)
        stats={}
        for name,label,color in [('baseline','Default fixed M/D','#b63d35'),('final','Final trained policy','#26794c')]:
            path=folder/f'final_{name}'/f'{name}_duration{d}.npz'
            with np.load(path) as archive:a={k:archive[k].copy() for k in archive.files}
            relative=a['theta']-a['theta'][0]
            stats[name]=dict(end_s=float(a['time'][-1]),max_pair_angle_deg=float(np.ptp(relative,axis=1).max()*180/np.pi),trajectory_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            machine_axis=axes[0] if name=='baseline' else axes[1]
            for machine in range(10):
                machine_axis.plot(a['time'],a['frequency'][:,machine],label=f'VSG{machine+1}',linewidth=1.4 if machine==1 else .7,alpha=1 if machine==1 else .7)
            axes[2].plot(a['time'],a['frequency'][:,1],label=label,color=color)
            axes[3].plot(a['time'],np.ptp(a['frequency'],axis=1),label=label,color=color)
            axes[4].plot(a['time'],np.ptp(relative,axis=1)*180/np.pi,label=label,color=color)
        axes[0].set(title=f'Fault {d:.2f}s | Default fixed M/D | full 100us physics',ylabel='10 VSG frequencies (Hz)')
        axes[1].set(title='Final trained policy',ylabel='10 VSG frequencies (Hz)')
        axes[2].set(ylabel='VSG2 frequency (Hz)')
        axes[3].set(ylabel='Max pair frequency gap (Hz)')
        axes[4].set(ylabel='Pairwise angle displacement (deg)',xlabel='Physical time (s)');axes[4].axhline(360,color='0.4',ls='--')
        for ax in axes:ax.set(xlim=(0,30));ax.axvspan(10,10+d,color='orange',alpha=.12);ax.grid(alpha=.2);ax.legend(ncol=5 if ax in axes[:2] else 1,fontsize=8)
        fig.tight_layout();image=assets/f'fault_{d:.2f}s.png';fig.savefig(image,dpi=160);plt.close(fig)
        entries.append(dict(duration_s=d,baseline=b,final=f,diagnostics=stats,figure=str(image)))
        figures.append(f'### 故障 {d:.2f} 秒\n\n![故障 {d:.2f} 秒对照](survival_frontier_curves/{image.name})')
    successful=[e['duration_s'] for e in entries if e['final']['success']]
    table=['| 故障时长 | 默认参数 | 最终策略 | 默认失步时刻 | 最终失步时刻 |','|---|---|---|---|---|']
    for e in entries:
        b,f=e['baseline'],e['final']
        table.append(f"| {e['duration_s']:.2f} 秒 | {'存活' if b['success'] else '失步'} | {'存活' if f['success'] else '失步'} | {b['slip_s'] if b['slip_s'] is not None else '未发生'} | {f['slip_s'] if f['slip_s'] is not None else '未发生'} |")
    rounds=['| 训练区间 | n_minibatch | 追加轮次 | 预算 | 实际新增步 | 精细评估未通过点 |','|---|---|---|---|---|---|']
    for r in journal['rounds']:rounds.append(f"| {r['band_low']:.2f}–{r['band_high']:.2f} 秒 | {r.get('n_minibatch',24)} | {r['addition']} | {r['requested_steps']:,} | {r['actual_steps']:,} | {r['failed_durations']} |")
    summary=dict(journal=journal,evaluations=entries,successful_fixed_grid=successful,additional_steps=sum(r['actual_steps'] for r in journal['rounds']),
                 default_definition='Original per-machine fixed M/D; zero actions',cumulative_joint_steps=journal.get('initial_cumulative_joint_steps',1800000)+sum(r['actual_steps'] for r in journal['rounds']),scope='Single seed and fixed source-startup initial state; full 100us final grid')
    report.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    text=rf'''# 随机故障时长课程的预算扩展与终点结果

　　随机区间从 0.6–0.7 秒开始，通过完整 100 μs 当前及已学网格后增加 0.1 秒。最后在 {journal['band_low']:.2f}–{journal['band_high']:.2f} 秒区间连续三轮追加预算仍未全部通过，按预定规则结束。此次追加 {summary['additional_steps']:,} 联合环境步。最终策略通过的固定网格点为 {successful}。

## 预算与推进记录

{chr(10).join(rounds)}

　　每个新区间追加预算依次为 60 万、120 万、240 万联合步。训练回合在当前区间按 100 μs 命令时钟均匀采样，独立评估间隔为 0.01 秒。连续两次粗步长网格通过可提前结束采样，但区间推进仍以全过程 100 μs 复核为准。学习失败与数值执行错误分别记录；程序错误不能计入三轮未通过。

　　完整 rollout 为 24×512=12288 条联合环境转移。原设置每个 minibatch 为 512 条，对应 n_minibatch=24；若触发补充实验，则保持完整 batch，采用 n_minibatch=1，每次 actor 更新包含 122880 条智能体样本。每轮设置在上表和训练 manifest 中记录，切换后重新执行三轮预算规则。沿用权重和 Adam 状态，属于续训比较，不能视作独立同初始权重消融。

　　继承策略及 Adam 状态，回合初态和 RNG 在各轮重新初始化。单一 seed=7、同一拓扑和初态，没有多训练种子验证。停止说明当前设置下连续追加预算未学会完整区间，不证明该场景不存在可行控制策略。若某些点在中途权重通过而最终权重失败，逐轮日志仍保留，不能抹去训练过程中的变化。

## 默认参数与最终策略

{chr(10).join(table)}

　　默认策略定义为原始逐机 M/D 固定参数，即零动作。双方使用相同零状态启动、故障位置、100 μs 全过程积分和 30 秒期限。默认轨迹失步后提前终止，图中没有将剩余时间补成虚构轨迹。最终曲线对应最后一轮最终权重，不把阶段最佳权重混入统一对照。

## 每 0.01 秒的轨迹对照

{chr(10).join(figures)}

## 目标与范围

　　采用纯生存奖励，未失稳时累计奖励，连续机对相角相对于回合起点达到 $2\pi$ 时惩罚并结束。没有恢复阈值。原始 M/D 动作范围为各机基线的 0.25–4 倍，10 ms 决策，命令平滑系数 0.2。未来切除时刻不提供给 actor。数值失败排除在 PPO 数据之外。

　　每张图分别显示默认参数与最终策略的十机频率，并叠加比较 VSG2 频率、最大机间频差与机对相角位移。频率和振荡只作为诊断曲线，不重新加入奖励门槛。通过有限时域固定网格不能证明连续时长、随机初态或永久稳定。此报告没有将快速后端等同于 MATLAB/SPS，原生命令回放也不能替代原生在线闭环。

　　结构化证据为 [结果 JSON](survival_frontier_results.json)。预算与训练路径保存在 `{folder}`，每轮权重、源码快照、日志和评估轨迹保持独立。逐点曲线目录为 `survival_frontier_curves`。
'''
    report.write_text(text);print(report)
if __name__=='__main__':main()
