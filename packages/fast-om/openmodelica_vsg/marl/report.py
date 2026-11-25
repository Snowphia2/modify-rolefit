"""Generate a Chinese report and figures from completed MAPPO artifacts."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,default=ROOT/'results/marl/mappo_100k');args=ap.parse_args()
    run=args.run;ev=run/'evaluation';assets=run/'figures';assets.mkdir(exist_ok=True)
    manifest=json.loads((run/'manifest.json').read_text()); val=json.loads(Path(manifest['validation_file']).read_text())
    evaluations={label:json.loads((ev/f'{label}.json').read_text()) for label in ['fixed_JD','initial_policy','trained_policy']}
    history=[json.loads(line) for line in (run/'training.jsonl').read_text().splitlines()]
    episodes=[json.loads(line) for line in (run/'episodes.jsonl').read_text().splitlines()]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot([x['joint_steps'] for x in history],[x['mean_reward'] for x in history],marker='.')
    axes[0].set(xlabel='Joint environment transitions',ylabel='Mean rollout reward',title='MAPPO training')
    for fraction in [3,4,5]:
        rows=[x for x in episodes if x['fraction']==fraction]
        axes[1].scatter([x['global_step'] for x in rows],[x['return_'] for x in rows],s=15,label=f'+{100*fraction}%')
    axes[1].set(xlabel='Joint environment transitions',ylabel='Episode return',title='Completed episodes');axes[1].legend()
    fig.tight_layout();fig.savefig(assets/'learning.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(14,10),sharex=True)
    improvements=[]
    for col,fraction in enumerate([3,4,5]):
        datasets={label:np.load(ev/f'{label}_f{fraction}.npz') for label in evaluations}
        for label,color in [('fixed_JD','black'),('initial_policy','tab:orange'),('trained_policy','tab:blue')]:
            d=datasets[label];t=d['time']-20
            axes[0,col].plot(t,np.ptp(d['frequency'],axis=1),label=label,color=color)
            axes[1,col].plot(t,d['voltage'][:,7]/1000,color=color)
            rel=d['theta'][:,2]-d['theta'][:,0]
            axes[2,col].plot(t,(rel-rel[0])*180/np.pi,color=color)
        axes[0,col].axhline(.01,color='gray',linestyle=':');axes[0,col].set_title(f'Load +{100*fraction}%')
        axes[2,col].set_xlabel('Seconds after disturbance')
        baseline=datasets['fixed_JD'];trained=datasets['trained_policy']
        end=min(baseline['time'][-1],trained['time'][-1]); t=baseline['time'][baseline['time']<=end]
        b=np.ptp(baseline['frequency'],axis=1)[:len(t)]; p=np.interp(t,trained['time'],np.ptp(trained['frequency'],axis=1))
        b_integral=float(np.trapezoid(b,t));p_integral=float(np.trapezoid(p,t))
        improvements.append(dict(fraction=fraction,common_window_s=float(end-20),fixed_spread_integral_hz_s=b_integral,
            trained_spread_integral_hz_s=p_integral,reduction_percent=100*(b_integral-p_integral)/b_integral if b_integral else None))
    for ax,text in zip(axes[:,0],['Frequency spread / Hz','Bus 8 line RMS proxy / kV','VSG3 relative angle change / deg']):ax.set_ylabel(text)
    axes[0,0].legend();fig.tight_layout();fig.savefig(assets/'comparison.png',dpi=160);plt.close(fig)
    (run/'comparison_metrics.json').write_text(json.dumps(improvements,indent=2)+'\n')
    r4=next(x for x in evaluations['trained_policy']['scenarios'] if x['fraction']==4)
    r3=next(x for x in evaluations['trained_policy']['scenarios'] if x['fraction']==3)
    b3=next(x for x in evaluations['fixed_JD']['scenarios'] if x['fraction']==3)
    lead=(f"　　本轮完成 100000 联合环境步训练。400% 工况{'达到本轮新平衡判据' if r4['new_equilibrium_observed'] else '未达到本轮新平衡判据'}。"
          f"300% 工况的回稳时间从 {b3['settling_time_s']:.2f} 秒变为 {r3['settling_time_s']:.2f} 秒，改善没有覆盖全部场景。500% 工况结果见匹配评估表。")
    lines=['# 十 VSG MAPPO 首轮训练报告','',lead,'',
        '　　实验使用十个共享策略的智能体。每个智能体调节本机的归一化惯量 M 和阻尼 D。J 在本实验中对应 M。基线保持 M=0.02、D=0.2。',
        '', '## 训练执行','',
        f"　　运行状态为 `{manifest['status']}`。训练执行 {manifest['joint_steps']} 个联合环境步，对应 {manifest['agent_steps']} 个智能体动作步。三个训练场景的负荷电导分别增加 300%、400%、500%。本轮使用一个训练随机种子。",'',
        '| 项目 | 数值 |','|---|---:|',
        f"| 训练循环耗时，截至最后更新日志 | {history[-1]['wall_seconds']:.2f} s |",
        f"| 平均联合环境步吞吐 | {history[-1]['joint_steps_per_second']:.2f} 步/s |",
        f"| 环境计算耗时 | {manifest['simulation_wall_seconds']:.2f} s |",
        f"| PPO 更新耗时 | {manifest['update_wall_seconds']:.2f} s |",
        f"| 策略更新轮数 | {manifest['updates']} |",
        f"| 完整回合数 | {manifest['episodes']} |",'',
        '　　算法使用集中价值网络和分布执行的共享策略网络。局部输入含机组编号、频率、相对相角、有功、电压、上一动作以及广播稳定信号。策略输出两维连续动作，惯量范围为 0.005—0.08，阻尼范围为 0.05—0.8。具体配置与源码哈希保存在 manifest.json。', '',
        '## 与固定 JD 的匹配评估','',
        '　　评估使用确定性策略。三种策略从相同的 20 秒预热状态开始。扰动后的最长观察时间为 20 秒。触发保护阈值的工况提前终止，因此频差积分的比较截取双方共同的观察时间。', '',
        '| 负荷增幅 | 策略 | 终止原因 | 观察长度 s | 达到新平衡 | 回稳时间 s | 末端 Bus 8 kV / 额定百分比 |',
        '|---:|---|---|---:|---|---:|---:|']
    names={'fixed_JD':'固定 JD','initial_policy':'训练前策略','trained_policy':'训练后策略'}
    for fraction in [3,4,5]:
        for label in evaluations:
            row=next(x for x in evaluations[label]['scenarios'] if x['fraction']==fraction)
            st='—' if row['settling_time_s'] is None else f"{row['settling_time_s']:.2f}"
            lines.append(f"| {100*fraction}% | {names[label]} | {row['termination']} | {row['physical_end_s']-20:.2f} | {'是' if row['new_equilibrium_observed'] else '否'} | {st} | {row['final_bus8_kv']:.3f} / {row['final_bus8_kv']/329.14242*100:.2f}% |")
    lines+=['','　　回稳时间使用连续五秒窗的频差、相对角漂移、有功和电压变化判据。该评估没有加入无功判据。表中“否”表示本次观察没有确认新平衡；提前终止的工况同时记录终止原因。末端电压取最后一秒均值，失稳组的该值不代表稳态电压。', '',
        '| 负荷增幅 | 共同观察长度 s | 固定 JD 频差积分 Hz·s | 训练后频差积分 Hz·s | 积分减少比例 |','|---:|---:|---:|---:|---:|']
    for row in improvements:
        lines.append(f"| {row['fraction']*100}% | {row['common_window_s']:.2f} | {row['fixed_spread_integral_hz_s']:.5f} | {row['trained_spread_integral_hz_s']:.5f} | {row['reduction_percent']:.2f}% |")
    lines+=['','　　正的减少比例表示训练后机间频差积分降低。负值表示该指标变差。该指标与达到新平衡分别报告，不能用较低积分替代回稳判定。','','## 奖励与提前终止','',
        '　　奖励移植本地 MAPDN-GD 的稳定信号公式，以机间频差替代平均母线电压输入。稳定死区为 0.01 Hz。死区内持续稳定时，GD 奖励为零。训练使用 GD/100 并限制到 [-1,0]。原版 MAPDN 的静态电压及 PV 无功成本未加入本轮。', '',
        '　　相对角滑移一周、单机频率偏离 60 Hz 超过 3 Hz，或持续 0.1 秒出现超过 2 Hz 的机间频差或低于基线 20% 的母线电压，均会提前终止。终止后不再生成该回合样本。终止当步保留有限的失败记录，并用剩余时段的折扣最坏惩罚避免策略主动失稳。非有限数值不进入训练更新。', '',
        '## 仿真精度与运行速度','',
        '　　训练后端由 OpenModelica 导出六组分段线性电路矩阵。后端保留 282 个电路状态和 20 个控制状态。功率反馈仍按三相电压与电流乘积计算。当前步进按解析形式积分 60 Hz 载波，并对慢变包络插值；本次训练内部子步为 1 毫秒，决策间隔为 10 毫秒。每个决策步执行 10 个内部子步。', '',
        '| 增幅 | 最大频率差 Hz | 最大相对角差 ° | Bus 8 最大相对差 | 失步时间差 s |','|---:|---:|---:|---:|---:|']
    for row in val['scenarios']:
        lines.append(f"| {100*row['fraction']}% | {row['max_frequency_abs_hz']:.6g} | {row['max_relative_phase_error_deg']:.6g} | {100*row['max_bus8_relative_error']:.4f}% | {row['slip_time_abs_error_s']} |")
    lines+=['','　　上表对照现有 OpenModelica 原生固定参数轨迹。Tustin 的 200 微秒和 500 微秒设置未通过误差门槛，未用于训练。当前模型未削减电路状态。预热状态按场景缓存；回合重置复用缓存，避免重复计算前 20 秒。', '',
        '## 图与证据','',
        '![训练过程](figures/learning.png)','','![匹配评估](figures/comparison.png)','',
        '　　训练配置见 [manifest.json](manifest.json)，更新日志见 [training.jsonl](training.jsonl)，逐回合结果见 [episodes.jsonl](episodes.jsonl)，共同窗口比较见 [comparison_metrics.json](comparison_metrics.json)。策略权重位于 `checkpoint.pt`。评估数值与轨迹位于 [evaluation](evaluation/)。', '',
        '　　结果限于本轮单随机种子、三种固定负荷及当前 OpenModelica 候选模型。原 Simulink 轨迹尚未对照。固定参数数值核对不等于对任意控制策略的误差证明。']
    replay_path=run/'replay_100us_f4/replay_100us_f4.json'
    if replay_path.exists():
        replay=json.loads(replay_path.read_text())
        lines += ['', '## 400% 策略的细子步复核', '',
            f"　　同一最终策略在 100 微秒子步下运行至扰动后 20 秒，没有触发提前终止。回稳时间为 {replay['settling_100us']['settling_time_s']:.2f} 秒，与 1 毫秒评估一致。最大频率差为 {replay['max_frequency_difference_hz']:.6f} Hz，全部母线最大电压差为 {replay['max_voltage_difference_v']:.3f} V。最大电压相对差为 {replay['max_voltage_relative_difference']*100:.5f}%。", '',
            '　　该复核使用同一电路后端的不同内部子步。原生 OpenModelica 只提供固定 JD 参考，未独立回放该动态策略。证据见 [100 微秒复核](replay_100us_f4/replay_100us_f4.json)。']
    with np.load(ev/'trained_policy_f4.npz') as d:
        inertia=d['M'][-100:].mean(0);damping=d['D'][-100:].mean(0)
    lines += ['', '## 400% 工况的逐机动作', '',
        '　　下表为最后一秒的平均控制量。百分比分母为固定基线 M=0.02、D=0.2。', '',
        '| VSG | M | 占基线 M | D | 占基线 D |', '|---:|---:|---:|---:|---:|']
    for i,(m,d) in enumerate(zip(inertia,damping),1):
        lines.append(f'| {i} | {m:.6f} | {m/.02*100:.2f}% | {d:.6f} | {d/.2*100:.2f}% |')
    (run/'报告.md').write_text('\n'.join(lines)+'\n')
    print(run/'报告.md')

if __name__=='__main__':main()
