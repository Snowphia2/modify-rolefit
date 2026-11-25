"""Matched full-horizon frozen-policy comparison; slip does not reset plots."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

from openmodelica_vsg.ieee118.network import dump
from openmodelica_vsg.ieee118.plant import FaultPlant
from openmodelica_vsg.ieee118.env import FaultEnv, FaultConfig, recovery_metrics, recovered
from openmodelica_vsg.ieee118.mappo import MAPPOPolicy
from openmodelica_vsg.ieee118.validate import fingerprints

DURATIONS = [.85,.90,.95,1.00]


def simulate(output, checkpoint_path):
    torch.set_num_threads(1)
    checkpoint = torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    assert checkpoint['source_hashes']==fingerprints(), 'Source differs from frozen checkpoint'
    policy=MAPPOPolicy(checkpoint['obs_dim'],checkpoint['state_dim'],checkpoint['n_agents'])
    policy.load_state_dict(checkpoint['policy']);policy.eval()
    config=FaultConfig(**checkpoint['environment'])
    plant=FaultPlant(8,h=.0001,fault_buses=tuple(checkpoint['fault_buses']))
    env=FaultEnv(plant,config); obs,state=env.reset(durations=DURATIONS*2)
    records={key:[env.state[key].copy()] for key in ('time','frequency','theta','power')}
    records['M']=[env.M.copy()];records['D']=[env.D.copy()]
    start=time.perf_counter()
    for step in range(env.horizon):
        actions=policy.act(torch.from_numpy(obs),torch.from_numpy(state),True)[0].numpy()
        actions[:4]=0
        obs,state,_,_,_,info=env.step(actions)
        if info['invalid_transition'].any():raise FloatingPointError('Numerical failure during full horizon comparison')
        for key in records:records[key].append((env.M if key=='M' else env.D if key=='D' else env.state[key]).copy())
        if (step+1)%100==0:
            dump(output/'progress.json',dict(simulation_time_s=float(plant.time[0]),wall_s=time.perf_counter()-start))
            print('time',round(plant.time[0],2),'wall',round(time.perf_counter()-start,1),flush=True)
    outcomes=[]
    for i in range(8):
        label='baseline' if i<4 else 'mappo';duration=DURATIONS[i%4]
        arrays={key:np.asarray(rows)[:,i] for key,rows in records.items()}
        np.savez_compressed(output/f'{label}_{duration:.2f}.npz',**arrays)
        metrics=recovery_metrics(arrays['frequency'][-env.width:],arrays['theta'][-env.width:])
        no_slip=plant.first_slip[i]<0
        cleared=np.all(plant.actual_open[i]>=0) and np.max(plant.actual_open[i])<=config.horizon_s-config.window_s
        outcomes.append(dict(label=label,duration_s=duration,success=bool(no_slip and cleared and recovered(metrics,config)),
                             survived=bool(no_slip),terminal_window_recovered=bool(recovered(metrics,config)),
                             slip_s=None if no_slip else float(plant.first_slip[i]),actual_open_s=plant.actual_open[i].tolist(),
                             max_frequency_spread_hz=float(np.ptp(arrays['frequency'],axis=1).max()),
                             max_angle_displacement_deg=float(plant.max_slip[i]*180/np.pi),
                             M_min=float(arrays['M'].min()),M_max=float(arrays['M'].max()),
                             D_min=float(arrays['D'].min()),D_max=float(arrays['D'].max()),**metrics))
    dump(output/'comparison.json',dict(outcomes=outcomes,h_s=.0001,horizon_s=config.horizon_s,
                                     machine_buses=list(plant.machine_ids),source_hashes=fingerprints(),
                                     checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                                     cumulative_joint_steps=checkpoint['cumulative_joint_steps'],wall_s=time.perf_counter()-start,
                                     semantics='No reset or early termination after slip; continued trajectory is diagnostic; no device protections'))


def plot_and_report(output):
    data=json.loads((output/'comparison.json').read_text());rows=data['outcomes'];buses=data['machine_buses']
    import subprocess
    font_path=subprocess.check_output(['fc-match','-f','%{file}','Noto Serif CJK SC'],text=True).strip()
    font_manager.fontManager.addfont(font_path)
    family=font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams.update({'font.family':family,'axes.unicode_minus':False,'font.size':11})
    colors=plt.cm.turbo(np.linspace(.03,.97,54));lookup={(r['label'],r['duration_s']):r for r in rows}
    for duration in DURATIONS:
        fig,axes=plt.subplots(2,1,figsize=(14,8),sharex=True,sharey=True)
        traces=[]
        for label in ('baseline','mappo'):
            with np.load(output/f'{label}_{duration:.2f}.npz') as trace:traces.append(dict(trace))
        fmin=min(t['frequency'].min()/60 for t in traces);fmax=max(t['frequency'].max()/60 for t in traces)
        margin=max(.0004,(fmax-fmin)*.08)
        for ax,label,trace,title in zip(axes,('baseline','mappo'),traces,('原始配置：固定 M=0.02、D=0.2','MAPPO：54机动态调节 M、D')):
            row=lookup[label,duration]
            for j in range(54):ax.plot(trace['time'],trace['frequency'][:,j]/60,color=colors[j],lw=.85,alpha=.8)
            ax.axvline(10,color='#c44',ls='--',lw=1.3)
            ax.axvline(10+duration,color='#df931a',ls='--',lw=1.3)
            ax.axvspan(min(row['actual_open_s']),max(row['actual_open_s']),color='#df931a',alpha=.18)
            if row['slip_s'] is not None:ax.axvline(row['slip_s'],color='black',ls=':',lw=1.2)
            ax.set_title(title+' ｜ '+('30秒回稳验收通过' if row['success'] else f"整周失步于 {row['slip_s']:.3f} 秒"),loc='left')
            ax.set_ylabel('频率 / 60 Hz（标幺）');ax.grid(alpha=.25);ax.set_ylim(fmin-margin,fmax+margin);ax.set_xlim(0,30)
            ax.legend(handles=[Line2D([0],[0],color='#c44',ls='--',label='故障投入 10秒'),Line2D([0],[0],color='#df931a',ls='--',label=f'切除命令 {10+duration:.2f}秒')],loc='upper left',ncol=2,fontsize=9)
        axes[-1].set_xlabel('时间 / 秒')
        fig.suptitle(f'IEEE118 · 54台VSG逐机频率 ｜ 故障持续 {duration:.2f} 秒',fontsize=16)
        fig.text(.5,.013,'上下图采用相同纵轴尺度；54条曲线全部绘制，同一机组颜色保持一致。全过程100 μs积分，失步后继续记录。',ha='center',fontsize=9)
        fig.tight_layout(rect=[0,.035,1,.95]);fig.savefig(output/f'comparison_{duration:.2f}.png',dpi=180);fig.savefig(output/f'comparison_{duration:.2f}.pdf');plt.close(fig)
        # Individual plots provide the eight requested machine-frequency views.
        for label,trace in zip(('baseline','mappo'),traces):
            fig,ax=plt.subplots(figsize=(14,5))
            for j in range(54):ax.plot(trace['time'],trace['frequency'][:,j]/60,color=colors[j],lw=.9,alpha=.8)
            ax.axvline(10,color='#c44',ls='--');ax.axvline(10+duration,color='#df931a',ls='--')
            ax.set(xlim=(0,30),ylim=(fmin-margin,fmax+margin),xlabel='时间 / 秒',ylabel='频率 / 60 Hz（标幺）',title=f'IEEE118 · {"固定M/D" if label=="baseline" else "MAPPO动态M/D"} · 故障持续 {duration:.2f} 秒')
            ax.grid(alpha=.25);fig.tight_layout();fig.savefig(output/f'{label}_{duration:.2f}.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    for duration in DURATIONS:
        for label in ('baseline','mappo'):
            with np.load(output/f'{label}_{duration:.2f}.npz') as trace:
                text=f'{duration:.2f}秒 '+('固定M/D' if label=='baseline' else 'MAPPO')
                style='--' if label=='baseline' else '-'
                axes[0].plot(trace['time'],np.ptp(trace['frequency'],axis=1),ls=style,label=text)
                displacement=trace['theta']-trace['theta'][0]
                axes[1].plot(trace['time'],np.ptp(displacement,axis=1)*180/np.pi,ls=style,label=text)
    axes[0].set_ylabel('机间最大频差 / Hz');axes[1].set_ylabel('机对相角累积位移 / 度');axes[1].set_xlabel('时间 / 秒');axes[1].axhline(360,color='black',ls=':',label='整周失步阈值360°')
    for ax in axes:ax.grid(alpha=.25);ax.legend(ncol=4,fontsize=8);ax.set_xlim(9.5,30)
    fig.tight_layout();fig.savefig(output/'synchronism_summary.png',dpi=180);plt.close(fig)
    text=['# IEEE118短路下固定参数与MAPPO控制对照','',
          '　　在本次四种故障时长的匹配对照中，MAPPO通过了 '+str(sum(r['success'] for r in rows if r['label']=='mappo'))+' 个场景的30秒回稳验收，原始固定M/D通过了 '+str(sum(r['success'] for r in rows if r['label']=='baseline'))+' 个。该结果用于评价相对原始默认配置的改善，统计对象为四个确定性场景，不作为随机场景成功率估计。','',
          '## 对照设置','',
          '　　网络包含118个母线、186条支路和54台VSG，每台VSG对应一个Agent。故障位于69号母线，10秒投入三相接地短路，持续0.85、0.90、0.95、1.00秒后发出切除命令。本文沿用“切机时间”的讨论口径，但模型实际操作为短路器切除故障，没有执行发电机脱网。触点按各相电流过零开断。','',
          '　　固定配置各机M=0.02、D=0.2。MAPPO调节逐机M、D，参数范围为基线的0.25–4倍，动作平滑系数0.2，每10 ms决策。四种时长采用同一冻结检查点、相同完整潮流初态和全过程100 μs积分，轨迹每10 ms保存。模型采用IEEE118潮流网络的全VSG扩展、恒阻抗负荷及Z0=Z1三相假设。','',
          f"　　策略来自0.96–1.06秒区间第一轮追加训练完成检查点，累计 {data['cumulative_joint_steps']:,} 个联合步。选择该已完成且精细评估通过至1.02秒的检查点，避免使用仍在更新的训练权重。SHA-256：`{data['checkpoint_sha256']}`。训练进程继续独立运行。",'',
          '　　30秒回稳验收要求全过程无整周失步，并在末两秒内满足机间最大频差小于0.01 Hz、单机频率峰峰值小于0.01 Hz、机对相角变化小于0.5°。失步后的轨迹继续记录至30秒用于观察，首次整周失步仍记为任务失败，后续频率接近不能抹去该失败。','',
          '## 结果与方法收益','',
          '| 故障时长秒 | 控制方式 | 30秒回稳验收 | 首次失步秒 | 末段机间频差Hz | 末段单机波动Hz | 末段相角变化° |','|---:|---|---|---:|---:|---:|---:|']
    for duration in DURATIONS:
        for label in ('baseline','mappo'):
            r=lookup[label,duration];text.append(f"| {duration:.2f} | {'固定M/D' if label=='baseline' else 'MAPPO'} | {'通过' if r['success'] else '失败'} | {r['slip_s'] if r['slip_s'] is not None else '无'} | {r['sync_hz']:.6g} | {r['oscillation_hz']:.6g} | {r['angle_deg']:.6g} |")
    text.extend(['','　　方法的已验证收益体现在更长故障下仍避免整周失步并恢复同步。原始参数已测回稳边界为0.86–0.87秒；冻结策略此前精细网格通过至1.02秒。本次1.00秒匹配对照进一步提供逐机轨迹证据。相对于默认已通过网格点0.86秒，1.02秒增加0.16秒，约18.6%；该比例描述已测网格点改善，不代表连续临界切除时间的精确估计。','',
                 '　　0.85秒属于默认可恢复范围，该场景主要检查算法介入后能否保持已有能力。0.90、0.95、1.00秒用于检查默认配置之外的扰动耐受能力。各图绘制全部54台机组，纵轴采用f/60 Hz，上下两图具有相同尺度；图中红色虚线为故障投入，橙色虚线为切除命令，阴影为实际逐相开断区间，黑色点线标记首次失步。',''])
    text.extend(['　　本次继续至30秒的完整轨迹显示，0.90、0.95、1.00秒固定参数场景在整周滑移后，末段也满足频率和相角波动阈值。因此本次结果支持MAPPO避免过程中的整周失步，不能支持“固定配置在这些时长下永久无法回稳”的结论。此前默认0.86–0.87秒边界是全过程无失步的任务边界。','',
                 '| 故障时长秒 | 固定M/D最大机间频差Hz | MAPPO最大机间频差Hz |','|---:|---:|---:|'])
    for duration in DURATIONS:
        text.append(f"| {duration:.2f} | {lookup['baseline',duration]['max_frequency_spread_hz']:.6f} | {lookup['mappo',duration]['max_frequency_spread_hz']:.6f} |")
    text.extend(['','　　在0.90、0.95、1.00秒三组中，MAPPO同时降低最大瞬态机间频差。0.85秒两种配置均通过，但MAPPO最大瞬态机间频差高于默认配置；当前方法没有在全部指标和全部场景中占优。当前训练目标包含避免失步与期限内回稳，没有单独优化瞬态峰值或恢复速度。',''])
    for duration in DURATIONS:text.extend([f'## 故障持续{duration:.2f}秒','',f'![{duration:.2f}秒固定M/D与MAPPO逐机频率](comparison_{duration:.2f}.png)',''])
    text.extend(['## 同步指标汇总','','![机间频差与相角位移对照](synchronism_summary.png)','',
                 '　　相角累积位移指标补充频率曲线，显示已发生整周滑移的轨迹。部分基线可能在整周滑移后重新接近同步，但仍违反本任务全过程无失步的要求；这些轨迹不能表述为数学意义上永久无法恢复。','',
                 '## 证据范围与复现','','　　结论限于固定潮流初态、69号母线短路、单一训练种子及当前全VSG模型。当前对照只证明相对原始固定参数的收益，尚未比较最优固定M/D，也未证明动态策略优于固定高阻尼控制。策略轨迹来自精细快速电气后端，尚无该冻结策略的原生OpenModelica回放证据；此前原生对照验证的是默认基线。模型没有加入过流或热保护。','',
                 '　　数值轨迹、实际开断时刻、参数上下界与源码哈希保存在 `comparison.json` 和八份 `.npz` 文件中。独立单图为 `baseline_时长.png` 与 `mappo_时长.png`，上下对照图同时提供PNG与PDF。冻结权重保存为 `checkpoint.pt`，来源记录为 `provenance.json`。',''])
    (output/'report.md').write_text('\n'.join(text))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--plot-only',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    if not args.plot_only:simulate(args.output,args.output/'checkpoint.pt')
    plot_and_report(args.output)
