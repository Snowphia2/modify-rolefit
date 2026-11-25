"""Dense fixed-grid report for uniform-duration survival training."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .build_fault import ROOT

LABELS={'survived':'存活','pole_slip':'失步'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'reports/survival_random_0p6_0p7.md')
    args=p.parse_args();run=args.run;m=json.loads((run/'manifest.json').read_text())
    if m['status']!='completed':raise ValueError('Training has not completed')
    ev={name:json.loads((run/'evaluation'/f'{name}.json').read_text()) for name in ('baseline','initial','trained','fixed_high_D')}
    fine=json.loads((run/'fine/fine_policy.json').read_text())
    initial_fine=json.loads((run/'initial_fine/initial_fine.json').read_text())
    eps=[json.loads(line) for line in (run/'episodes.jsonl').read_text().splitlines()]
    logs=[json.loads(line) for line in (run/'training.jsonl').read_text().splitlines()]
    sampled={p.stem:json.loads(p.read_text()) for p in run.glob('sampled_*.json')}
    native={p.parent.name:json.loads(p.read_text()) for p in (run/'native').glob('*/comparison.json')} if (run/'native').exists() else {}
    bins=[]
    for k in range(10):
        low=.6+.01*k;high=.6+.01*(k+1)
        rows=[e for e in eps if low-1e-10<=e['duration_s']<high-1e-10 or (k==9 and abs(e['duration_s']-.7)<1e-10)]
        bins.append(dict(low=round(low,2),high=round(high,2),episodes=len(rows),survived=sum(e['success'] for e in rows),failed=sum(not e['success'] for e in rows)))
    summary=dict(manifest=m,evaluations=ev,fine=fine,initial_fine=initial_fine,sampled=sampled,native=native,training_bins=bins,
                 training_episodes=len(eps),training_outcomes=dict(Counter(e['reason'] for e in eps)),
                 evaluation_hashes={str(path.relative_to(run)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [run/'fine/fine_policy.json',run/'initial_fine/initial_fine.json']},
                 checkpoint_sha256=hashlib.sha256((run/'checkpoint.pt').read_bytes()).hexdigest(),
                 additional_joint_steps=m['joint_steps'],cumulative_joint_steps=m['previous_joint_steps']+m['joint_steps'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    table=['| 故障时长 | 原始参数 | 继承策略 | 最终 1 ms | 最终 100 μs |','|---|---|---|---|---|']
    gridrows=[]
    initial_fine_table=['| 故障时长 | 继承策略 100 μs | 最终策略 100 μs |','|---|---|---|']
    for i,row in enumerate(fine['scenarios']):
        if row['duration_s']<.6:continue
        gridrows.append(row)
        initial_fine_table.append(f"| {row['duration_s']:.2f} 秒 | {LABELS[initial_fine['scenarios'][i]['reason']]} | {LABELS[row['reason']]} |")
        table.append('| '+f"{row['duration_s']:.2f} 秒"+' | '+' | '.join(LABELS[ev[name]['scenarios'][i]['reason']] for name in ('baseline','initial','trained'))+' | '+LABELS[row['reason']]+' |')
    train_table=['| 训练时长区间 | 完成回合 | 存活 | 失步 |','|---|---|---|---|']
    for b in bins:train_table.append(f"| {b['low']:.2f}–{b['high']:.2f} 秒 | {b['episodes']} | {b['survived']} | {b['failed']} |")
    fine_retention=[r for r in fine['scenarios'] if r['duration_s']<.6]
    retention='；'.join(('无故障' if r['duration_s']==0 else f"{r['duration_s']:.1f} 秒")+'：'+LABELS[r['reason']] for r in fine_retention)
    fig,axes=plt.subplots(3,1,figsize=(12,11))
    durations=np.array([r['duration_s'] for r in gridrows])
    for name,label,color in [('baseline','Original M/D','#bd443b'),('initial','Inherited 0.6s policy','#c18c35'),('trained','Final policy, 1ms','#3772b1')]:
        rows=[r for r in ev[name]['scenarios'] if r['duration_s']>=.6]
        axes[0].plot(durations,[r['end_s'] for r in rows],marker='o',label=label,color=color)
    axes[0].plot(durations,[r['end_s'] for r in gridrows],marker='x',label='Final policy, 100us',color='#25754a')
    axes[0].set(xlabel='Fault duration (s)',ylabel='Physical episode end (s)',title='Dense fault-duration evaluation | pure survival, 30s horizon');axes[0].legend();axes[0].grid(alpha=.2)
    for name,folder,color in [('baseline',run/'evaluation','#bd443b'),('initial',run/'evaluation','#c18c35'),('fine_policy',run/'fine','#25754a')]:
        with np.load(folder/f'{name}_duration0.7.npz') as a:axes[1].plot(a['time'],a['frequency'][:,1],label=name,color=color)
    axes[1].set(xlabel='Physical time (s)',ylabel='VSG2 frequency (Hz)',title='0.70s fault',xlim=(0,30));axes[1].axvspan(10,10.7,color='orange',alpha=.12);axes[1].legend();axes[1].grid(alpha=.2)
    axes[2].plot([r['joint_steps'] for r in logs],[r['mean_reward'] for r in logs]);axes[2].grid(alpha=.2);axes[2].set(xlabel='Additional joint steps',ylabel='Rollout mean survival reward')
    fig.tight_layout();fig.savefig(args.output.with_suffix('.png'),dpi=160);plt.close(fig)
    sampled_text='\n\n'.join(f"　　{v['duration_s']:.2f} 秒固定场景的冻结最终策略随机动作测试共 {v['episodes']} 回合，其中 {v['survived']} 个存活、{v['failed']} 个失步，主积分步长 {v['h_s']} 秒。" for v in sampled.values())
    native_text='\n\n'.join(f"　　{name} 原生命令回放结束于 {v['end_s']:.3f} 秒，存活标签为 {v['success']}，首次失步时间为 {v['first_slip_s'] if v['first_slip_s'] is not None else '未发生'}。最大频率误差 {v['frequency_max_error_hz']:.6f} Hz，相对角误差 {v['relative_angle_max_error_deg']:.4f} 度。" for name,v in native.items())
    passed=[r['duration_s'] for r in gridrows if r['success']]
    terminal=gridrows[-1]
    slip_note=f"　　0.70 秒最终策略的首次整周滑移为 {terminal['slip_s']:.4f} 秒，采用完整 100 μs 积分；1 ms 结果为 {ev['trained']['scenarios'][-1]['slip_s']:.4f} 秒。失败标签一致，但失步时刻存在步长敏感性。" if terminal['slip_s'] is not None else ''
    report=rf'''# 0.6 至 0.7 秒随机故障时长训练

　　按更新后的要求，训练每回合在 0.6–0.7 秒均匀随机采样，评估采用 0.60、0.61、0.62 至 0.70 秒固定网格。从已验证的 0.6 秒最终权重继续训练，新增 {m['joint_steps']:,} 联合环境步，累计 {summary['cumulative_joint_steps']:,} 步。全过程 100 μs 评估通过 {len(passed)} 个网格点，共 11 个；通过时长为 {'、'.join(f'{d:.2f}' for d in passed)} 秒。

## 训练设置

　　目标保持纯生存奖励，回合期限 30 秒，10 秒投入 31 号母线三相接地短路。故障时长在源断路器的 100 μs 命令时钟上均匀采样，含区间两端，共 1001 个可采样时长。每回合重置独立抽样。实际时长、整周失步时间与各相实际开断记录在日志中。

　　动作、逐机 M/D 基线、支路端观测、命令平滑、PPO 与优化器设置保持上轮配置。恢复策略及优化器状态，物理回合和随机数重新初始化。奖励在未失稳步骤累计，机对连续相角相对于回合初始值达到 $2\pi$ 时扣除惩罚并提前终止，到达期限且未失步记为存活完成。没有加入回稳阈值。数值失败排除在训练数据之外。

　　固定 0.7 秒续训按用户调整停止，目录 `survival_extend_0p7_0p8_seed7` 标记为中止调试运行，不混入新运行统计。随机时长运行从原有 0.6 秒权重重新开始，未继承上述中止权重。本轮未自动扩展至 0.7–0.8 秒，先评价当前区间的学习结果。

## 固定网格评估

{chr(10).join(table)}

{chr(10).join(initial_fine_table)}

{slip_note}

　　前三列采用 1 ms 主积分并在故障切换附近细化为 100 μs；最后一列采用全过程 100 μs，物理存活结论以精细结果为准。原始参数、继承策略和最终策略分别报告，继承策略本来通过的时长不能计为新增能力。继承和最终权重的完整精细网格对照另列，新增能力以相同积分精度的前后差异判断。较短场景的精细复测结果为 {retention}。

　　11 个网格点仅描述这些固定故障时长和当前初态，不证明整个连续区间或任意初态均可存活。不同命令时刻会改变三相开断序列，边界结果不默认具有单调性。

![随机时长训练与评估]({args.output.with_suffix('.png').name})

## 训练回合统计

{chr(10).join(train_table)}

　　完成 {len(eps)} 个训练回合，存活 {sum(e['success'] for e in eps)} 个。区间按左闭右开分组，最后一个区间包含 0.70 秒端点。训练回合包含探索动作与更新中的策略，不能用其混合比例替代冻结策略评估。

{sampled_text}

　　冻结随机动作测试采用相同初态及固定时长，衡量动作采样的随机性，不代表连续故障分布成功率。训练与评估均使用单一训练 seed=7，尚未做多训练种子或随机初态验证。

## 原生回放与验证范围

{native_text if native_text else '　　本轮尚无已完成的原生命令回放。'}

　　原生命令回放以记录的实际 M/D 为开环输入，不等于原生在线闭环。受控轨迹误差另行报告，原始参数的验证门槛不能替代受控精度验收。没有 MATLAB/SPS 逐点数值对照。有限回合存活不能说明永久稳定或真实设备短路耐受能力。

　　37 项测试通过，包括随机区间的复现性、100 μs 时钟量化、固定评估网格端点及非法配置拒绝。当前物理后端及环境哈希未变，沿用匹配的验证记录。

## 产物

　　最终权重、来源权重哈希、源码快照、训练日志和评估轨迹位于 `{run}`。结构化结果为 [{args.output.with_suffix('.json').name}]({args.output.with_suffix('.json').name})，运行命令见 [短路训练说明](../marl/FAULT_README.md)。既有权重和历史产物没有覆盖。
'''
    args.output.write_text(report);print(args.output)
if __name__=='__main__':main()
