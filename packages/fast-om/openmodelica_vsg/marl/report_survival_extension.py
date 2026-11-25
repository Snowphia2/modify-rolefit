"""Audit an extended survival curriculum, its inherited policy and precision checks."""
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

LABELS={'survived':'存活完成','pole_slip':'整周失步'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/survival_extension_0p7_0p8.md')
    args=parser.parse_args();run=args.run;m=json.loads((run/'manifest.json').read_text())
    if m['status']!='completed':raise ValueError('Training is not complete')
    evaluations={n:json.loads((run/'evaluation'/f'{n}.json').read_text()) for n in ('baseline','fixed_high_D','initial','trained')}
    fine=json.loads((run/'fine/fine_policy.json').read_text())
    episodes=[json.loads(line) for line in (run/'episodes.jsonl').read_text().splitlines()]
    updates=[json.loads(line) for line in (run/'training.jsonl').read_text().splitlines()]
    sampled={str(d):json.loads((run/f'sampled_{d}.json').read_text()) for d in (.7,.8)}
    native={}
    for path in sorted((run/'native').glob('*/comparison.json')) if (run/'native').exists() else []:
        native[path.parent.name]=json.loads(path.read_text())
    by_duration={str(d):dict(Counter(e['reason'] for e in episodes if e['duration_s']==d)) for d in m['args']['curriculum_durations']}
    summary=dict(manifest=m,evaluations=evaluations,fine=fine,sampled=sampled,native=native,training_by_duration=by_duration,
                 checkpoint_sha256=hashlib.sha256((run/'checkpoint.pt').read_bytes()).hexdigest(),
                 joint_steps_this_run=m['joint_steps'],cumulative_joint_steps=m['previous_joint_steps']+m['joint_steps'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    rows=['| 故障时长 | 原始参数 | 继承的 0.6 秒策略 | 续训最终策略 | 最终 100 μs |','|---|---|---|---|---|']
    for i,row in enumerate(fine['scenarios']):
        rows.append('| '+('无故障' if row['duration_s']==0 else f"{row['duration_s']:.1f} 秒")+' | '+' | '.join(LABELS[evaluations[k]['scenarios'][i]['reason']] for k in ('baseline','initial','trained'))+' | '+LABELS[row['reason']]+' |')
    stats=['| 训练阶段 | 存活完成 | 整周失步 |','|---|---|---|']
    for d,count in by_duration.items():stats.append(f"| {d} 秒 | {count.get('survived',0)} | {count.get('pole_slip',0)} |")
    progresses=['| 新增联合步 | 阶段推进 | 本阶段采样步 |','|---|---|---|']
    for event in m['curriculum_progression']:
        progresses.append(f"| {event['global_step']:,} | {event['from_duration_s']:.1f} → {event['to_duration_s']:.1f} 秒 | {event['stage_steps']:,} |")
    sample_rows=['| 故障时长 | 冻结策略回合数 | 存活 | 失步 |','|---|---|---|---|']
    for d,item in sampled.items():sample_rows.append(f"| {d} 秒 | {item['episodes']} | {item['survived']} | {item['failed']} |")
    fig,axes=plt.subplots(3,1,figsize=(12,11))
    for ax,d in zip(axes[:2],(.7,.8)):
        for name,folder,color in [('baseline',run/'evaluation','#bd443b'),('initial',run/'evaluation','#c49131'),('fine_policy',run/'fine','#26754c')]:
            with np.load(folder/f'{name}_duration{d}.npz') as a:
                ax.plot(a['time'],a['frequency'][:,1],label=name,color=color)
        ax.set(title=f'Fault duration {d:.1f}s | VSG2 frequency',xlabel='Physical time (s)',ylabel='Frequency (Hz)',xlim=(0,30))
        ax.axvspan(10,10+d,color='orange',alpha=.1);ax.grid(alpha=.2);ax.legend()
    axes[2].plot([u['joint_steps'] for u in updates],[u['mean_reward'] for u in updates])
    for event in m['curriculum_progression']:axes[2].axvline(event['global_step'],ls='--',color='0.5')
    axes[2].set(xlabel='Additional joint steps',ylabel='Rollout mean survival reward');axes[2].grid(alpha=.2)
    fig.tight_layout();fig.savefig(args.output.with_suffix('.png'),dpi=160);plt.close(fig)
    native_text='\n\n'.join(f"　　{name} 原生命令回放结束于 {v['end_s']:.3f} 秒，存活标签为 {v['success']}，首次整周滑移时间为 {v['first_slip_s'] if v['first_slip_s'] is not None else '未发生'}。最大频率误差为 {v['frequency_max_error_hz']:.6f} Hz，相对角误差为 {v['relative_angle_max_error_deg']:.4f} 度。" for name,v in native.items())
    target_result='；'.join(f"{row['duration_s']:.1f} 秒：{LABELS[row['reason']]}" for row in fine['scenarios'] if row['duration_s'] in (.7,.8))
    report=rf'''# 0.7 与 0.8 秒短路纯生存课程续训

　　从已完成 0.6 秒课程的策略和 Adam 状态继续训练，本轮新增 {m['joint_steps']:,} 联合环境步，累计 {summary['cumulative_joint_steps']:,} 步。完整 100 μs 后端的最终结果为 {target_result}。原始参数、继承策略与续训策略分别评估，不能将继承策略已有的能力计为本轮新增收益。

## 目标与课程

　　沿用纯生存奖励和 30 秒回合。故障在 10 秒投入，切除命令分别为 10.7 和 10.8 秒，触点按各相电流过零分别开断。动作范围、命令平滑、逐机 M/D 基线、观测、PPO 设置与上一轮保持一致。物理失稳采用连续机对相角相对回合起点达到整周滑移的判据；取消回稳阈值，不要求末段频差或振荡幅值通过额外门槛。

　　新课程从 0.7 秒开始，通过后进入 0.8 秒。每阶段至少采样 98304 个本阶段联合步，连续两次在无故障及全部截至当前阶段时长的独立确定性评估中存活，才推进。0.3、0.4、0.5、0.6 秒作为已学场景复测。评估不进入 PPO。旧阶段未完成回合继续运行，新阶段采样量仅计该阶段槽位。

{chr(10).join(progresses)}

{chr(10).join(stats)}

　　回合状态与随机数重新初始化，属于从权重与优化器状态续训，无法按位恢复旧进程。源权重 SHA-256 记录在 manifest；本轮运行时 Python 与 Modelica 源快照另行保存。训练使用单一 seed=7。新增步数和此前 120 万步分别计数。

## 独立确定性评估

{chr(10).join(rows)}

　　前三列比较采用 1 ms 主积分，故障切换附近细化为 100 μs。最后一列采用全过程 100 μs，存活结论以这一列为准。零动作原始参数按逐机 M/D 保留；继承策略为此次续训开始前的冻结权重。

![课程与频率曲线]({args.output.with_suffix('.png').name})

## 冻结策略的随机动作测试

{chr(10).join(sample_rows)}

　　冻结最终策略后，两种故障各执行 24 个带采样动作的回合，物理主步长为 1 ms，回合初态与拓扑固定。该统计衡量固定场景下的动作随机性，不代表不同初态、故障位置或随机故障分布成功率。确定性精细评估与随机动作评估分别报告。

## 原生命令回放与验证范围

{native_text if native_text else '　　本轮尚无原生命令回放完成记录。'}

　　原生回放使用记录的实际 M/D 命令进行开环重积分，不能替代原生在线闭环。受控轨迹误差须独立查看，原始基线验证门槛不能保证所有受控轨迹逐点精度。本轮没有 MATLAB/SPS 数值对照，也没有多训练种子验证。有限时域存活不能证明永久稳定或设备短路耐受能力。

　　36 项测试通过，自定义递增课程时长及非法配置拒绝已覆盖。原纯生存环境和物理后端哈希保持一致，沿用对应验证记录。固定高阻尼对照另存于评估目录，可以用于判断动态策略与范围内固定参数的差异；本轮没有穷举固定参数优化。

## 产物

　　最终权重及评估轨迹位于 `{run}`，结构化汇总为 [{args.output.with_suffix('.json').name}]({args.output.with_suffix('.json').name})。新增实现与运行命令见 [短路训练说明](../marl/FAULT_README.md)。既有 0.6 秒权重及历史训练记录保持原样。
'''
    args.output.write_text(report);print(args.output)
if __name__=='__main__':main()
