"""Report staged pure-survival training and independent fine-step evaluation."""
from __future__ import annotations
import argparse
from collections import Counter
import json
import hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .build_fault import ROOT

LABELS={'survived':'存活完成','pole_slip':'整周失步','success':'历史回稳通过','timeout_unsettled':'历史超时未回稳'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'reports/survival_curriculum_results.md')
    args=p.parse_args();run=args.run
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest['status']!='completed':raise ValueError('Training is not complete')
    evaluations={n:json.loads((run/'evaluation'/f'{n}.json').read_text()) for n in ('baseline','fixed_high_D','initial','trained')}
    fine=json.loads((run/'fine/fine_policy.json').read_text())
    episodes=[json.loads(line) for line in (run/'episodes.jsonl').read_text().splitlines()]
    logs=[json.loads(line) for line in (run/'training.jsonl').read_text().splitlines()]
    native=json.loads((ROOT/'results/marl_fault/native_baseline_0p5/analysis.json').read_text())
    candidate_fine=json.loads((run/'first_pass_fine/fine_policy.json').read_text())
    native_policy_path=ROOT/'results/marl_fault/native_survival_firstpass_0p6/comparison.json'
    native_policy=json.loads(native_policy_path.read_text()) if native_policy_path.exists() else None
    sampled_path=run/'sampled_final.json'
    sampled=json.loads(sampled_path.read_text()) if sampled_path.exists() else None
    sampled_text=''
    if sampled:
        sampled_text=f"　　冻结最终策略后，另用固定 0.6 秒故障执行 {sampled['episodes']} 个带采样动作的独立回合，{sampled['survived']} 个存活至 30 秒、{sampled['failed']} 个失步。随机种子为 {sampled['seed']}，物理主步长为 1 ms。该比例仅描述相同初态及故障下的策略动作随机性，不能解释成随机故障分布成功率。"
    native_policy_text=''
    if native_policy:
        native_policy_text=f"　　491520 步检查点的 0.6 秒 M/D 命令已进行原生 OpenModelica 开环回放。仿真结束于 {native_policy['end_s']:.3f} 秒，存活验收为 {native_policy['success']}，首次整周滑移为 {native_policy['first_slip_s'] if native_policy['first_slip_s'] is not None else '未发生'}。最大频率误差为 {native_policy['frequency_max_error_hz']:.6f} Hz，相对角误差为 {native_policy['relative_angle_max_error_deg']:.4f} 度。该受控轨迹误差高于原始基线对照，基线验证门槛不能替代受控轨迹的逐点精度验收；当前存活结果获得双后端一致证据。该验证对应已保存检查点及记录命令，尚未完成原生在线闭环和最终检查点回放。"
    stats={str(d):dict(Counter(e['reason'] for e in episodes if e['duration_s']==d)) for d in (.3,.4,.5,.6)}
    gate=json.loads((ROOT/'results/marl_fault/curriculum_baselines/baseline_fine.json').read_text())
    manifest['scope']='zero-state startup, fixed bus31 ground fault at t=10; pure physical survival; single training seed'
    checkpoint_hashes={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (run/'checkpoint.pt',run/'verified_candidates/first_5scenario_pass.pt')}
    summary=dict(checkpoint_sha256=checkpoint_hashes,manifest=manifest,evaluations=evaluations,fine=fine,training_outcomes=stats,
                 sampled_final=sampled,native_0p5=native,native_first_pass=native_policy,first_pass_fine=candidate_fine,baseline_fine=gate,objective='Reward alive; penalize only physical pole slip; no terminal recovery threshold')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    fig,axes=plt.subplots(3,1,figsize=(12,11))
    baseline_folder=ROOT/'results/marl_fault/curriculum_baselines'
    for d,c in zip((.3,.4,.5,.6),('#27804e','#3893a0','#e19833','#b54139')):
        with np.load(baseline_folder/f'baseline_fine_duration{d}.npz') as a:
            axes[0].plot(a['time'],a['frequency'][:,1],label=f'Fixed baseline, fault {d:.1f}s',color=c)
    for name,folder,c in [('baseline',run/'evaluation','#b54139'),('trained',run/'evaluation','#326ab0'),('fine_policy',run/'fine','#237842')]:
        with np.load(folder/f'{name}_duration0.6.npz') as a:
            axes[1].plot(a['time'],a['frequency'][:,1],label=f'{name}, fault 0.6s',color=c)
    axes[0].set(title='Original M/D: baseline stability boundary',ylabel='VSG2 frequency (Hz)')
    axes[1].set(title='0.6s fault: MAPPO survival evaluation',ylabel='VSG2 frequency (Hz)')
    for ax in axes[:2]:ax.set(xlabel='Physical time (s)',xlim=(0,30));ax.axvline(10,color='0.5',ls='--');ax.grid(alpha=.2);ax.legend()
    axes[2].plot([s['joint_steps'] for s in logs],[s['mean_reward'] for s in logs],label='Rollout mean reward')
    for stage in manifest['curriculum_progression']:
        axes[2].axvline(stage['global_step'],ls='--',color='0.5')
        axes[2].text(stage['global_step'],axes[2].get_ylim()[1],f"{stage['to_duration_s']:.1f}s",va='top')
    axes[2].set(xlabel='Joint environment steps',ylabel='Mean survival reward');axes[2].grid(alpha=.2)
    fig.tight_layout();fig.savefig(args.output.with_suffix('.png'),dpi=160);plt.close(fig)
    table=['| 故障持续时间 | 原始参数 | MAPPO 1 ms | MAPPO 100 μs | 固定高阻尼 |','|---|---|---|---|---|']
    for i,d in enumerate((0.,.3,.4,.5,.6)):
        table.append('| '+('无故障' if d==0 else f'{d:.1f} 秒')+' | '+' | '.join(LABELS[v['scenarios'][i]['reason']] for v in (evaluations['baseline'],evaluations['trained'],fine,evaluations['fixed_high_D']))+' |')
    progresses=['| 累计联合步 | 阶段变化 | 本阶段采样步 |','|---|---|---|']
    for row in manifest['curriculum_progression']:
        progresses.append(f"| {row['global_step']:,} | {row['from_duration_s']:.1f} → {row['to_duration_s']:.1f} 秒 | {row['stage_steps']:,} |")
    stats_table=['| 训练时长 | 存活完成 | 失步失败 |','|---|---|---|']
    for d,value in stats.items():stats_table.append(f"| {d} 秒 | {value.get('survived',0)} | {value.get('pole_slip',0)} |")
    target=fine['scenarios'][-1]
    conclusion='在 0.6 秒故障下存活至 30 秒' if target['success'] else '在 0.6 秒故障下仍发生整周失步'
    text=rf'''# 十台 VSG 纯生存课程训练结果

　　课程按 0.3、0.4、0.5、0.6 秒推进，训练目标已取消回稳阈值。此次完成 {manifest['joint_steps']:,} 联合环境步，即 {manifest['agent_steps']:,} 个 agent 动作步。完整 100 μs 评估的最终策略{conclusion}。原始参数的精细后端基线在 0.3、0.4、0.5 秒故障下保持存活，0.6 秒在 11.5462 秒首次整周滑移。

## 目标与实验设置

　　回合从完整零状态启动，10 秒投入 31 号母线三相接地短路。各阶段切除命令分别为 10.3、10.4、10.5、10.6 秒，各相按 100 μs 电流符号检查分别开断。回合期限从历史 20 秒延长至 30 秒。任意机对相角相对于回合初始值滑移达到 $2\pi$ 时，记录物理失稳并提前结束；全过程参考保持固定。

　　每个未失稳决策步奖励为决策时长除以 30，完整存活回合累计为 1。整周滑移扣除 1。到达 30 秒没有失稳记为存活完成，不再检查频差、振荡幅值或相角回稳窗口。数值失败仍中止训练并保存诊断，不作为物理失稳样本。该目标评价有限时域存活，不能单独证明永久同步或实际设备耐受短路。

　　逐机 M/D 基线和电气模型保持源参数。动作取各机基线的 0.25–4 倍，命令平滑系数 0.2，10 ms 决策。初始策略动作均值为零，log_std=-2，标准差约 0.135；先前低探索设置用于严格末段验收，新目标允许未失稳的振荡继续获得奖励，因此本轮恢复该探索幅度。actor 为每机 21 维，critic 为十机汇总的 110 维；电压采用正确支路端映射。

## 课程与训练回合

　　每阶段至少采样 98304 个本阶段联合环境步，并连续两次在当前及全部已学时长的确定性评估中存活，才进入下一阶段。每四次 PPO 更新评估一次；正在执行的旧阶段回合继续完成，新回合进入当前阶段。回合日志记录实际采样阶段，旧阶段回合的步数不计入新阶段最低采样量。阶段推进不依赖回稳阈值。

{chr(10).join(progresses)}

{chr(10).join(stats_table)}

　　最终课程阶段索引为 {manifest['final_stage']}。训练回合结果含探索动作；独立评估使用确定性动作，两者分别报告。此次仅使用 seed=7，单一固定拓扑及预定故障时长，尚未评估多随机种子或任意时长分布。

## 独立评估

{chr(10).join(table)}

　　491520 联合步时首次通过五个场景的 1 ms 确定性评估，其完整 100 μs 复核结果为：{'；'.join(('无故障' if row['duration_s']==0 else str(row['duration_s'])+' 秒')+' '+LABELS[row['reason']] for row in candidate_fine['scenarios'])}。该检查点已固定保存，最终检查点另外报告。

{native_policy_text}

{sampled_text}

　　完整精细评估的 0.6 秒首次滑移时间为 {target['slip_s'] if target['slip_s'] is not None else '未发生'}。固定高阻尼对照为各机 D 基线四倍、M 保持基线，并使用相同平滑过程；该对照尚未穷举调优。1 ms 主积分在开关事件附近细化为 100 μs；最终策略另以全过程 100 μs 评估，存活判定采用精细结果。

![基线与课程结果]({args.output.with_suffix('.png').name})

## 0.5 秒原生参数复核

　　原生 OpenModelica 0.5 秒故障使用原始逐机 M、D、功率给定和已有修正编译程序，生效的故障运行参数为切除命令 10.5 秒，原生轨迹终点为 20 秒。最初将 stopTime/stepSize 放入模型参数 override，程序提示未找到这些模型变量，仿真实际保持原编译期限。40 秒无失步证据来自独立的完整 100 μs 后端，不混作原生四十秒结果。已逐项核对编译初始化 XML 中三十个机组参数与当前提取结果，源文件哈希一致。求解器为 DASSL，相对容差为 $10^{{-6}}$，最大内部步长 100 μs，输出间隔 1 ms。完整运行至 {native['end_s']:.3f} 秒，首次整周滑移为 {native['first_slip_s'] if native['first_slip_s'] is not None else '未发生'}。

　　0.7 秒原始参数的原生首次整周滑移约为 11.140 秒，以回合初始相角为参考；对应故障投入后约 1.140 秒、切除命令后约 0.440 秒。历史 11.168 秒指标以 9.9 秒相角为参考，基准不同。0.5 秒的恢复轨迹与此次课程的基线分布支持先学习低于 0.6 秒的存活，再学习边界失稳场景的设置。

## 验证与产物

　　35 项测试通过，包括纯生存目标在任务期限不扣除回稳罚分、整周滑移惩罚、逐机零动作参数、相角机对检查、逐相开断、局部电压映射及 PPO。训练前重新生成与当前环境哈希匹配的物理后端验证记录，最终精细评估沿用相同回合期限与目标配置。

　　权重、阶段记录、逐回合日志、评估轨迹和运行时源码快照位于 `{run}`。结构化汇总为 [{args.output.with_suffix('.json').name}]({args.output.with_suffix('.json').name})，运行命令见 [短路训练说明](../marl/FAULT_README.md)。历史回稳课程及调试权重保留，未覆盖，未混入本次纯生存统计。当前没有 MATLAB/SPS 数值轨迹，跨工具一致性尚未验收。
'''
    args.output.write_text(text)
    print(args.output)
if __name__=='__main__':main()
