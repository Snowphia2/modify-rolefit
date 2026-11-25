"""Report the corrected machine-voltage experiment without mixing debug weights."""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .build_fault import ROOT

def main():
    run=ROOT/'results/marl_fault/mappo_corrected_voltage_seed7'
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest['status']!='completed':raise ValueError('Training not completed')
    evaluations={name:json.loads((run/'evaluation'/f'{name}.json').read_text()) for name in ('baseline','fixed_high_D','initial','trained')}
    episodes=[json.loads(l) for l in (run/'episodes.jsonl').read_text().splitlines()]
    training=[json.loads(l) for l in (run/'training.jsonl').read_text().splitlines()]
    outcomes={str(d):dict(Counter(e['reason'] for e in episodes if e['duration_s']==d)) for d in sorted({e['duration_s'] for e in episodes})}
    native={}
    for name in ('native_fixed_high_D','native_trained_corrected'):
        file=ROOT/'results/marl_fault'/name/'comparison.json'
        if file.exists():native[name]=json.loads(file.read_text())
    finepath=run/'fine/fine_policy.json'
    fine=json.loads(finepath.read_text()) if finepath.exists() else None
    fine_text=''
    if fine:
        coarse=evaluations['trained']['scenarios']; fine_rows=fine['scenarios']
        matches=all(a['reason']==b['reason'] for a,b in zip(coarse,fine_rows))
        fine_text=f"五个场景的终止标签与 1 ms 结果{'一致' if matches else '存在差异'}。0.7 秒精细积分首次滑移为 {fine_rows[3]['slip_s']:.4f} 秒。"
    if fine and evaluations['trained']['scenarios'][2]['reason']!=fine['scenarios'][2]['reason']:
        fine_text+='0.59 秒在 1 ms 下为超时未回稳，100 μs 下于 12.209 秒失步。两者均失败，但失败类型存在积分步长敏感性；该场景的存活判定采用精细积分结果。'
    summary=dict(manifest=manifest,evaluations=evaluations,training_outcomes=outcomes,episodes=len(episodes),
                 successes=sum(e['success'] for e in episodes),native=native,fine=fine,
                 validation=json.loads((ROOT/'results/marl_fault/validation/h0.001.json').read_text()),
                 electrical_validation=json.loads((ROOT/'results/marl_fault/validation/electrical_outputs.json').read_text()),
                 debug_experiment_steps=2100000,scope='Corrected machine branch voltage; debug weights excluded')
    report=ROOT/'reports/fault_mappo_implementation_results.md'
    report.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    fig,ax=plt.subplots(3,1,figsize=(11,10))
    for name,label,color in [('baseline','Original M/D','#af3d32'),('fixed_high_D','Fixed high D','#37814b'),('trained','MAPPO','#356cb1')]:
        with np.load(run/'evaluation'/f'{name}_duration0.7.npz') as a:
            ax[0].plot(a['time'],a['frequency'][:,1],label=label,color=color)
            ax[1].plot(a['time'],np.ptp(a['frequency'],axis=1),label=label,color=color)
    for axis in ax[:2]:axis.axvspan(10,10.7,alpha=.15,color='orange');axis.grid(alpha=.25);axis.legend();axis.set(xlim=(0,20),xlabel='Physical time (s)')
    ax[0].set(ylabel='VSG2 frequency (Hz)',title='Corrected branch-voltage observation | 300,000 joint steps')
    ax[1].set(ylabel='Maximum pair frequency gap (Hz)')
    ax[2].plot([s['joint_steps'] for s in training],[s['mean_reward'] for s in training]);ax[2].grid(alpha=.25)
    ax[2].set(xlabel='Joint environment steps',ylabel='Rollout mean reward')
    fig.tight_layout();fig.savefig(report.with_suffix('.png'),dpi=160);plt.close(fig)
    labels={'success':'成功','pole_slip':'失步','timeout_unsettled':'超时未回稳'}
    rows=['| 故障持续时间 | 原始参数 | 固定高阻尼 | MAPPO |','|---|---|---|---|']
    for i,d in enumerate((0.,.3,.59,.7,.8)):
        rows.append('| '+('无故障' if d==0 else f'{d:.2f} 秒')+' | '+' | '.join(labels[evaluations[n]['scenarios'][i]['reason']] for n in ('baseline','fixed_high_D','trained'))+' |')
    target=evaluations['trained']['scenarios'][3]
    slip_text=f"{target['slip_s']:.4f} 秒" if target['slip_s'] is not None else '未发生'
    native_text='\n\n'.join(f'　　{name}：成功标签 {r["success"]}，最大频率误差 {r["frequency_max_error_hz"]:.6f} Hz，相对角误差 {r["relative_angle_max_error_deg"]:.4f} 度，原生首次滑移时间 {r["first_slip_s"] if r["first_slip_s"] is not None else "未发生"}。' for name,r in native.items())
    frequencies=target['metrics']
    conclusion='通过目标场景回稳验收' if target['success'] else '未通过目标场景回稳验收'
    fine_table=''
    if fine:
        fine_table='\n\n| 故障持续时间 | 100 μs MAPPO 复核 |\n|---|---|\n'+'\n'.join('| '+('无故障' if e['duration_s']==0 else f"{e['duration_s']:.2f} 秒")+' | '+labels[e['reason']]+' |' for e in fine['scenarios'])
    text=rf'''# 十台 VSG 短路 RL 实现与训练结果

　　短路 MAPPO 系统已实现并完成修正观测后的 300000 联合环境步训练，等于 3000000 个 agent 动作步。最终策略{conclusion}。本轮完成 {len(episodes)} 个训练回合，成功 {sum(e['success'] for e in episodes)} 个。固定高阻尼在五个固定评估场景通过，0.7 秒故障的原生 OpenModelica 回放也通过。当前结果不支持动态策略优于固定参数的结论。

## 确定性评估

{chr(10).join(rows)}

　　上表采用训练主步长 1 ms，故障切换附近细化为 100 μs。最终策略的完整 100 μs 复核如下。
{fine_table}

　　原始参数在 0.7 秒故障下首次整周滑移为 {evaluations['baseline']['scenarios'][3]['slip_s']:.4f} 秒。最终策略首次滑移为 {slip_text}。固定高阻尼的完整两秒稳定证据在最后触点开断后 {evaluations['fixed_high_D']['scenarios'][3]['recovery_after_clear_s']:.3f} 秒成立；该恢复时间包含两秒验收窗口。

　　成功率仅按固定场景分别报告。单一 seed=7 和五个确定性工况不能给出随机故障分布的成功率。0.8 秒只用于外推评估。初期课程使用无故障、0.1、0.15、0.2 和 0.3 秒故障；0.3 秒独立评估通过才提高故障时长。最终课程阶段为 {manifest['final_stage']}。因为 0.3 秒评估始终未通过，所以课程未推进至 0.7 秒训练；目标场景结果属于外推评估，不能解释成已经完成目标故障的专项训练。

![训练与频率曲线](fault_mappo_implementation_results.png)

## 实现与设置

　　八种逐相触点拓扑由当前 Modelica 源导出，均保留 282 个电气状态，拓扑切换保留电感电流和电容电压。三相故障电阻 0.001 Ω，共地电阻 0.01 Ω，并联开态电阻 1 MΩ。开断命令记录各相电流符号，以 100 μs 检查电流过零，分别记录实际开断时刻。电气子步检查所有机对的连续相角滑移。频率和相角另有二十个控制器状态。

　　环境从完整零状态启动，10 秒故障投入，20 秒任务截止。逐机 M、D 来自修正后源参数；零动作保留各机基线。动作范围为基线的 0.25–4 倍，10 ms 决策，命令平滑系数 0.2。初始动作均值为零，log_std=-4，标准差约 0.0183。共享 actor 使用 21 维局部观测，critic 使用 110 维十机汇总物理量。电压观测来自各机支路端，覆盖变压器内部节点，actor 不读取未来切除命令时刻。

　　奖励每步为 $\Delta t/20$，失步或终点未回稳扣除 1。所有成功轨迹运行至统一终点。末段完整两秒要求机间频差和单机频率峰峰值小于 0.01 Hz，机对相角范围小于 0.5 度。这些阈值用于本轮工程验收，尚未完成统一标定。未增加连续误差奖励、低电压失败条件或未标定的频率保护。

　　PPO 采用 24 个环境槽、512 帧 rollout、四个 epoch、gamma=0.9995、GAE lambda=0.995，学习率 0.0003。20 秒按任务终止处理；rollout 截断使用真实后继价值。非有限状态写出诊断并中止，不进入 PPO。

## 验证与范围

　　34 项测试通过，覆盖任务终止、零动作逐机参数、共同振荡、所有机对相角滑移、逐相开断、数值失败排除、局部电压映射和 PPO。固定参数原生对照失步前最大频率误差为 0.003068 Hz，相对参考机角误差为 0.3624 度；三相实际开断时刻一致。完整二十秒最大频率误差为 0.005557 Hz。相角失步相对于 episode 时间零计算，历史 11.168 秒记录采用 9.9 秒参考，二者基准不同。

　　电气输出补充检查排除切换前后 20 ms 及启动最初 20 ms：失步前功率 RMSE 为 0.103 MW，最大误差 3.861 MW，31 号母线线电压 RMSE 为 0.00419 kV，最大误差 0.0332 kV。该检查未作为所有受控场景的统一精度保证。

{native_text}

　　100 μs 后端确定性复核{'已完成' if fine else '尚未完成'}。{fine_text}原生回放按记录的 M/D 命令进行开环重积分；原生在线闭环和 MATLAB/SPS 数值一致性尚未验收。模型没有过流或热保护，同步结果不能代表设备短路耐受能力。固定高阻尼比较使用同样的命令平滑，目标为各机阻尼基线的四倍，惯量不变；属于范围内的固定控制对照，尚未穷举优化固定参数。

## 调试实验与学习限制

　　此前四次实验共 2100000 联合环境步使用错配电压观测，权重保留为调试产物，详见 [调试记录](fault_mappo_debug_experiments.md)。错配来源是将母线 30–39 顺序电压分配给十机，实际部分 VSG 连接其他母线或变压器内部节点。正式首轮修正为各机支路端电压，从零重新训练，没有沿用这些权重。

　　调试实验中，log_std=-2 的探索回合没有成功样本；降低到 -4 后产生成功样本。该对照说明探索扰动会影响严格末段验收，但未证明它是学习失败的唯一原因。修正后系统仍需通过任务结果评估学习能力。后续实验可检查边界课程的推进粒度、参数空间探索和长时间奖励传递；当前未隔离这些机制的作用。存活奖励没有提供成功轨迹间的恢复速度差异，当前不能声称已经优化恢复速度。

## 产物与复现

　　正式首轮权重位于 `openmodelica_vsg/results/marl_fault/mappo_corrected_voltage_seed7/checkpoint.pt`。相同目录保存初始与阶段权重、训练日志、逐回合记录、评估轨迹和运行时源码快照。结构化汇总为 [结果 JSON](fault_mappo_implementation_results.json)，实现命令见 [运行说明](../marl/FAULT_README.md)。构建和完整轨迹按仓库规则保留在本地，报告、曲线和汇总位于版本管理范围。报告没有替代完整训练与仿真产物。
'''
    report.write_text(text)
    print(report)
if __name__=='__main__':main()
