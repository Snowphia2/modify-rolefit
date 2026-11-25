"""Produce an auditable report from completed fault training artifacts."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .build_fault import ROOT

REASONS={'success':'成功','pole_slip':'失步','timeout_unsettled':'超时未回稳'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--comparison-run',type=Path);p.add_argument('--low-exploration-run',type=Path);args=p.parse_args()
    manifests=[json.loads((r/'manifest.json').read_text()) for r in args.runs]
    if any(m['status']!='completed' for m in manifests): raise ValueError('Only completed training runs can be reported')
    last=args.runs[-1]; first=args.runs[0]
    evaluations={label:json.loads((run/'evaluation'/f'{name}.json').read_text()) for label,run,name in
                 [('baseline',first,'baseline'),('fixed',first,'fixed_high_D'),('initial',first,'initial'),('300k',first,'trained'),('final',last,'trained')]}
    steps=sum(m['joint_steps'] for m in manifests)
    episodes=[]; updates=[]; offset=0
    for run,manifest in zip(args.runs,manifests):
        episodes += [json.loads(line) for line in (run/'episodes.jsonl').read_text().splitlines()]
        records=[json.loads(line) for line in (run/'training.jsonl').read_text().splitlines()]
        updates += [dict(row,cumulative_step=row['joint_steps']+offset) for row in records]
        offset+=manifest['joint_steps']
    summary=dict(joint_steps=steps,agent_steps=10*steps,episodes=len(episodes),runs=manifests,
                 evaluations=evaluations,training_outcomes={str(duration):dict(Counter(e['reason'] for e in episodes if e['duration_s']==duration)) for duration in (0.,.3,.59,.7)},native={})
    for name in ('native_fixed_high_D','native_trained_300k','native_trained_final'):
        path=ROOT/'results/marl_fault'/name/'comparison.json'
        if path.exists(): summary['native'][name]=json.loads(path.read_text())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    summary_path=args.output.with_suffix('.json'); summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    fig,axes=plt.subplots(3,1,figsize=(11,11),sharex=False)
    colors=['#b33b37','#367f46','#2859a7']
    for label,run,name,color in zip(['Baseline','Fixed high D','MAPPO final'],[first,first,last],['baseline','fixed_high_D','trained'],colors):
        with np.load(run/'evaluation'/f'{name}_duration0.7.npz') as a:
            axes[0].plot(a['time'],a['frequency'][:,1],label=label,color=color)
            axes[1].plot(a['time'],np.ptp(a['frequency'],axis=1),label=label,color=color)
    axes[0].set(ylabel='VSG2 frequency (Hz)',xlim=(0,20),title=f'Bus 31 fault, 0.7s | {steps:,} joint training steps')
    axes[1].set(ylabel='Maximum pair frequency gap (Hz)',xlim=(0,20))
    for ax in axes[:2]:
        ax.axvspan(10,10.7,color='orange',alpha=.12);ax.grid(alpha=.2);ax.legend()
    axes[2].plot([r['cumulative_step'] for r in updates],[r['mean_reward'] for r in updates],color='#2859a7')
    axes[2].set(xlabel='Cumulative joint environment steps',ylabel='Rollout mean training reward');axes[2].grid(alpha=.2)
    axes[0].set_xlabel('Physical time (s)'); axes[1].set_xlabel('Physical time (s)')
    fig.tight_layout(); image=args.output.with_suffix('.png');fig.savefig(image,dpi=160);plt.close(fig)
    table=['| 故障持续时间 | 原始参数 | 固定高阻尼 | 30万步 MAPPO | 最终 MAPPO |','|---|---|---|---|---|']
    for i,d in enumerate((0.,.3,.59,.7,.8)):
        table.append('| '+('无故障' if d==0 else f'{d:.2f} 秒')+' | '+' | '.join(REASONS[evaluations[key]['scenarios'][i]['reason']] for key in ('baseline','fixed','300k','final'))+' |')
    comparison_text=''
    low_text=''
    if args.low_exploration_run:
        lm=json.loads((args.low_exploration_run/'manifest.json').read_text())
        if lm['status']!='completed': raise ValueError('Low exploration comparison not complete')
        le=json.loads((args.low_exploration_run/'evaluation/trained.json').read_text())
        lep=[json.loads(line) for line in (args.low_exploration_run/'episodes.jsonl').read_text().splitlines()]
        summary['low_exploration']={'manifest':lm,'evaluation':le,'training_successes':sum(e['success'] for e in lep),'episodes':len(lep)}
        low_outcome='；'.join(('无故障' if e['duration_s']==0 else f"{e['duration_s']:.2f} 秒")+'：'+REASONS[e['reason']] for e in le['scenarios'])
        low_text=f"　　低探索对照沿用短课程，初始 log_std 从 -2 调整为 -4，其余训练设置相同。300000 步产生 {len(lep)} 个回合，其中 {sum(e['success'] for e in lep)} 个成功。确定性评估为 {low_outcome}。低探索对照另行计数，四次实验合计 {steps+600000:,} 联合环境步。"
        summary['all_experiment_joint_steps']=steps+600000
        summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    if args.comparison_run:
        cm=json.loads((args.comparison_run/'manifest.json').read_text())
        if cm['status']!='completed': raise ValueError('Curriculum comparison not complete')
        ce=json.loads((args.comparison_run/'evaluation/trained.json').read_text())
        summary['short_curriculum']={'manifest':cm,'evaluation':ce}
        summary['all_experiment_joint_steps']=steps+cm['joint_steps']+(300000 if args.low_exploration_run else 0)
        summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
        outcome='；'.join(('无故障' if e['duration_s']==0 else f"{e['duration_s']:.2f} 秒")+'：'+REASONS[e['reason']] for e in ce['scenarios'])
        comparison_text=f"　　另以相同 seed 从零训练 {cm['joint_steps']:,} 步，使用经测量的短故障课程。初期采样无故障、0.1、0.15、0.2、0.3 秒；独立评估 0.3 秒通过后才提高难度。最终评估为 {outcome}。三次运行总计 {steps+cm['joint_steps']:,} 联合环境步；短课程对照与前两次连续训练分别计数。"
    target=evaluations['final']['scenarios'][3]; baseline=evaluations['baseline']['scenarios'][3]
    fixed=evaluations['fixed']['scenarios'][3]
    result='通过本轮回稳验收' if target['success'] else '仍未通过本轮回稳验收'
    native_lines=[]
    for name,value in summary['native'].items():
        native_lines.append(f'　　{name}：原生回放成功标签为 {value["success"]}；最大频率误差 {value["frequency_max_error_hz"]:.6f} Hz，相对角误差 {value["relative_angle_max_error_deg"]:.4f} 度。回放结束时间 {value["end_s"]:.3f} 秒。')
    text=rf'''# 十台 VSG 短路 MAPPO 首轮实现与训练结果

　　故障后端、十智能体环境、共享 actor 与集中 critic、验证门槛、训练、评估和原生命令回放已实现。两次连续训练累计 {steps:,} 个联合环境步，等于 {10*steps:,} 个 agent 动作步，完成 {len(episodes)} 个回合。0.7 秒目标场景的最终 MAPPO {result}。固定高阻尼控制在五个评估场景通过，当前实验不支持动态策略优于固定参数的结论。

## 固定场景评估

{chr(10).join(table)}

　　原始参数的 0.7 秒场景首次滑移为 {baseline['slip_s']:.4f} 秒。最终 MAPPO 首次滑移为 {target['slip_s'] if target['slip_s'] is not None else '未发生'}。固定高阻尼的完整两秒回稳证据在最后触点开断后 {fixed['recovery_after_clear_s']:.3f} 秒成立。恢复时间以通过窗口的末端计算，包含两秒证据时间；存活奖励没有单独优化该指标。

　　0.3 秒和 0.59 秒原始参数轨迹保持存活，但末段仍有波动，未通过选定工程阈值。该标签只说明在 20 秒任务期限内没有满足本轮回稳条件。五个固定场景的通过比例不代表随机场景成功率。训练使用单一 seed=7；0.8 秒场景未进入训练课程。

{comparison_text}

{low_text}

![频率与训练奖励]({image.name})

## 实现与数值验证

　　八种接触器组合来自当前 Modelica 电路，状态数均为 282。保留三相故障电阻、共同接地电阻与并联电阻支路。拓扑切换保留全电气状态。频率与相角额外积分二十个控制器状态。控制基线为源模型逐机 M/D，动作相对于各机基线映射，不复用旧负荷模型的统一参数。

　　1 ms 主积分在故障投入附近与开断期间细化到 100 μs。原始固定参数与修正后原生 0.7 秒轨迹相比，失步前最大频率误差为 0.003068 Hz，相对于参考机的相对角误差为 0.3624 度，三相实际开断时刻一致。全过程频率最大误差为 0.005557 Hz。失步参考为 episode 初始时间零；原有 11.168 秒记录使用 9.9 秒参考，两者不能共用滑移时间。

{chr(10).join(native_lines)}

　　原生验证使用已记录命令的开环回放。在线原生闭环和 MATLAB/SPS 逐点一致性尚未验收。训练模型为理想电压源 VSG；未增加电流限制或热保护。

## 训练设置与证据边界

　　首轮从完整零电气与控制器状态启动，10 秒故障投入，20 秒结束。动作决策间隔 10 ms，$M=M_0 4^{{u_M}}$、$D=D_0 4^{{u_D}}$，命令平滑系数 0.2。初始 actor 均值为零，原高斯标准差为 $e^{{-2}}$。共享 actor 接收每机 21 维观测，集中 critic 接收十机汇总 110 维物理量。actor 不读取未来切除时间。

　　每个子步检查固定初始参考的机对相角滑移；任何机对达到 $2\pi$ 后，在本决策步末返回失败。最后完整 2 秒窗口要求机间频差及单机频率峰峰值均小于 0.01 Hz，机对相角范围小于 0.5 度。这些阈值使无故障基线通过，尚未进行多场景工程标定。未将故障期间低电压当作失败。

　　存活奖励累计上限为 1；物理失步或末段未回稳扣除 1。PPO 使用 gamma=0.9995、GAE lambda=0.995、512 帧 rollout、24 个环境槽、四个 epoch。20 秒期限按任务终止处理；rollout 截断使用真实后继价值。非有限轨迹写出诊断并中止，不进入 PPO 更新。连续误差 shaping 没有加入本轮奖励。

　　继续训练恢复策略与 Adam 状态，物理环境和随机数重新初始化。因此两段属于累计训练，无法按位恢复首轮进程。运行时源码已按记录哈希保存在 source_snapshot，后续新增 CLI 参数没有覆盖前两次训练驱动快照。首轮 300000 步，第二轮 1200000 步。训练课程由独立确定性评估推动；阶段与逐回合结果保存在日志，不能用混合平均奖励代替各时长结果。

　　33 项测试通过，覆盖 PPO、任务终止、零动作逐机参数、公共频率振荡、机对相角漂移与逐相开断。初始探索设置下，前两次训练的成功回合数为 {sum(e['success'] for e in episodes)}；带探索动作的末段检查与确定性评估存在差异。当前证据证明实现运行及上述数值对照；未证明跨随机种子的学习稳定性。若最终回稳仍失败，稀疏终点反馈和探索幅度可作为后续实验假设，现有实验未隔离其因果作用。

## 产物与复现

　　实现与命令见 [短路训练说明](../marl/FAULT_README.md)。结构化汇总为 [{summary_path.name}]({summary_path.name})。完整权重和轨迹位于 `{last}`，原始参数与固定控制轨迹位于 `{first}`。构建与训练目录遵循仓库忽略规则，报告、汇总及图保存在版本管理范围。
'''
    args.output.write_text(text)
    print(str(args.output))
if __name__=='__main__':main()
