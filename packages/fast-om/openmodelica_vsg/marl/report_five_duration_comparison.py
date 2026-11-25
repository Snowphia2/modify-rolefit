"""Full-horizon scope-style frequency plots for five frozen-policy comparisons."""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .build_fault import ROOT
from .fault_env import FaultConfig,FaultEnv
from .fault_plant import FaultPlant
from .mappo import MAPPOPolicy
from .train import dump

DURATIONS=[.59,.64,.69,.74,.79]
COLORS=['#e5a000','#168aff','#ec7842','#69b443','#9263d1','#dc6683','#29b6b2','#aa895a','#6686b2','#d987c4']


def simulate(policy,config,folder,label):
    env=FaultEnv(FaultPlant(5,h=.0001),config)
    obs,state=env.reset(durations=DURATIONS)
    records={key:[env.state[key].copy()] for key in ('frequency','theta','time')}
    for key in ('M','D'):records[key]=[getattr(env,key).copy()]
    start=time.time()
    for step in range(env.horizon):
        if policy is None:actions=np.zeros((5,10,2))
        else:
            with torch.no_grad():actions=policy.act(torch.from_numpy(obs),torch.from_numpy(state),True)[0].numpy()
        # Deliberately retain full trajectories after slip; do not reset slots.
        obs,state,_,_,_,info=env.step(actions)
        if info['invalid_transition'].any():raise RuntimeError(f'Invalid full-horizon physics in {label} at step {step}')
        for key in ('frequency','theta','time'):records[key].append(env.state[key].copy())
        for key in ('M','D'):records[key].append(getattr(env,key).copy())
    arrays={key:np.stack(value) for key,value in records.items()}
    rows=[]
    for i,d in enumerate(DURATIONS):
        data={key:value[:,i] for key,value in arrays.items()}
        path=folder/f'{label}_{d:.2f}s.npz';np.savez_compressed(path,**data)
        frequency=data['frequency'];tail=frequency[data['time']>=25]
        displacement=np.ptp(data['theta']-data['theta'][0],axis=1)*180/np.pi
        rows.append(dict(duration_s=d,success=bool(env.plant.first_slip[i]<0),
            first_slip_s=None if env.plant.first_slip[i]<0 else float(env.plant.first_slip[i]),
            actual_open_s=env.plant.actual_open[i].tolist(),
            max_frequency_gap_hz=float(np.ptp(frequency,axis=1).max()),
            last5s_max_gap_hz=float(np.ptp(tail,axis=1).max()),
            last5s_max_individual_range_hz=float(np.ptp(tail,axis=0).max()),
            max_pair_displacement_deg=float(displacement.max()),
            final_mean_frequency_hz=float(frequency[-1].mean()),
            trajectory=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    dump(folder/f'{label}.json',dict(label=label,wall_s=time.time()-start,scenarios=rows))
    return rows


def draw(ax,data,row,title,limits):
    for i,color in enumerate(COLORS):
        ax.plot(data['time'],data['frequency'][:,i]/60,color=color,label=f'DG{i+1}',lw=1.4 if i==1 else .95)
    ax.axvline(10,color='#db5965',ls='--',lw=1,label='Fault onset 10 s')
    ax.axvline(10+row['duration_s'],color='#ec922e',ls='--',lw=1,label='Clear command')
    openings=row['actual_open_s'];ax.axvspan(min(openings),max(openings),color='#ec922e',alpha=.15,label='Phase openings')
    if row['first_slip_s'] is not None:ax.axvline(row['first_slip_s'],color='#666666',ls=':',lw=1,label='First pole slip')
    ax.set(title=title,xlabel='Time (s)',ylabel='Frequency (pu; base = 60 Hz)',xlim=(0,30),ylim=limits)
    ax.grid(alpha=.25);ax.legend(ncol=5,fontsize=7,loc='upper right')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    folder=args.output.resolve();folder.mkdir(parents=True,exist_ok=True)
    status=folder/'status.json';dump(status,dict(status='running',started_epoch=time.time()))
    try:
        torch.set_num_threads(1)
        saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        config=FaultConfig(**saved['environment'])
        assert config.horizon_s==30 and config.survival_only
        policy=MAPPOPolicy(saved['obs_dim'],saved['state_dim']);policy.load_state_dict(saved['policy']);policy.eval()
        comparisons={}
        for label,controller in [('baseline',None),('mappo',policy)]:
            path=folder/f'{label}.json'
            comparisons[label]=json.loads(path.read_text())['scenarios'] if path.exists() else simulate(controller,config,folder,label)
            print(f'{label} full-horizon evaluation complete',flush=True)
        report=ROOT/'reports/five_fault_durations_mappo_comparison.md'
        assets=report.parent/'five_fault_durations_mappo_figures';assets.mkdir(exist_ok=True)
        sections=[]
        for i,d in enumerate(DURATIONS):
            data={}
            for label in comparisons:
                with np.load(comparisons[label][i]['trajectory']) as archive:data[label]={k:archive[k].copy() for k in archive.files}
            low=min(a['frequency'].min()/60 for a in data.values());high=max(a['frequency'].max()/60 for a in data.values())
            margin=max((high-low)*.12,.0002);limits=(low-margin,high+margin)
            for label,title in [('baseline','Original fixed M/D'),('mappo','MAPPO adaptive M/D')]:
                fig,ax=plt.subplots(figsize=(13,5.8));draw(ax,data[label],comparisons[label][i],f'Fault duration {d:.2f} s | {title}',limits)
                fig.tight_layout();fig.savefig(assets/f'{label}_{d:.2f}s.png',dpi=180);fig.savefig(assets/f'{label}_{d:.2f}s.svg');plt.close(fig)
            fig,axes=plt.subplots(2,1,figsize=(13,10.5),sharex=True)
            for ax,label,title in zip(axes,['baseline','mappo'],['Original fixed M/D','MAPPO adaptive M/D']):
                draw(ax,data[label],comparisons[label][i],f'Fault duration {d:.2f} s | {title}',limits)
            fig.tight_layout();fig.savefig(assets/f'comparison_{d:.2f}s.png',dpi=180);plt.close(fig)
            fig,axes=plt.subplots(2,1,figsize=(13,10.5),sharex=True)
            for ax,label,title in zip(axes,['baseline','mappo'],['Original fixed M/D','MAPPO adaptive M/D']):
                draw(ax,data[label],comparisons[label][i],f'Fault duration {d:.2f} s | clear command {10+d:.2f} s | {title}',limits)
                ax.set_xlim(9.8,16)
                ax.set_xticks([10,10+d,11,12,13,14,15,16])
                ax.tick_params(axis='x',labelbottom=True)
            fig.tight_layout();fig.savefig(assets/f'zoom_{d:.2f}s.png',dpi=180);plt.close(fig)
            sections.append(f'## 故障持续 {d:.2f} 秒\n\n　　切除命令发生在 {10+d:.2f} 秒。上图为原始固定 M/D，下图为 MAPPO 动态 M/D，两图采用相同纵轴范围。\n\n'
                f'![故障 {d:.2f} 秒，切除 {10+d:.2f} 秒，局部放大](five_fault_durations_mappo_figures/zoom_{d:.2f}s.png)\n\n'
                f'![{d:.2f} 秒十机频率完整对照](five_fault_durations_mappo_figures/comparison_{d:.2f}s.png)\n\n'
                f'[固定 M/D 单图](five_fault_durations_mappo_figures/baseline_{d:.2f}s.png) · '
                f'[MAPPO 单图](five_fault_durations_mappo_figures/mappo_{d:.2f}s.png)')
        table=['| 故障持续时间 | 固定 M/D 首次失步 | MAPPO 首次失步 | 固定 M/D 末5秒最大机间频差 | MAPPO 末5秒最大机间频差 |',
               '|---|---|---|---|---|']
        for b,p in zip(comparisons['baseline'],comparisons['mappo']):
            slip=lambda row:'30 秒内未发生' if row['first_slip_s'] is None else f"{row['first_slip_s']:.4f} 秒"
            table.append(f"| {b['duration_s']:.2f} 秒 | {slip(b)} | {slip(p)} | {b['last5s_max_gap_hz']:.4f} Hz | {p['last5s_max_gap_hz']:.4f} Hz |")
        successes=[row['duration_s'] for row in comparisons['mappo'] if row['success']]
        failures=[row['duration_s'] for row in comparisons['baseline'] if not row['success']]
        mean_base=np.mean([row['last5s_max_gap_hz'] for row in comparisons['baseline']])
        mean_policy=np.mean([row['last5s_max_gap_hz'] for row in comparisons['mappo']])
        text='# 五组故障时长下固定 M/D 与 MAPPO 控制对照\n\n'
        text+=f'　　冻结的 MAPPO 权重在本次五组测试中通过 {len(successes)}/5 组 30 秒无失步评估，原始固定 M/D 有 {len(failures)}/5 组发生失步。故障持续时间为 0.59、0.64、0.69、0.74、0.79 秒。该比较表明，动态调节逐机惯量 M 与阻尼 D 能在本组故障条件下提高同步保持能力。\n\n'
        text+='　　故障在物理时间 10 秒投入；所列时间为故障持续时间，切除命令分别为 10.59、10.64、10.69、10.74、10.79 秒。此处沿用既有三相接地故障模型，图中展示故障开关切除，不涉及发电机退出。频率按 60 Hz 转为标幺值，DG2 使用蓝色曲线，与示例配色一致。\n\n'
        text+='## 控制效果\n\n'+'\n'.join(table)+'\n\n'
        text+=f'　　五组末 5 秒最大机间频差的均值，固定 M/D 为 {mean_base:.4f} Hz，MAPPO 为 {mean_policy:.4f} Hz。机间频差衡量各机同步程度；共同频率相对 60 Hz 的偏移另存于结果 JSON，不能把频率一致等同于额定频率恢复。\n\n'
        text+='　　方法的优势在于根据运行观测动态分配各机 M/D 调节量，在同一拓扑、故障位置和初态下，将较长故障的失步轨迹转为有限时域内保持同步的轨迹。固定参数对照使用原始逐机 M/D，没有调参搜索；因此本实验支持相对于该原始配置的改善。\n\n'
        text+='　　0.59 秒工况中，原始配置本身已经保持同步，MAPPO 没有新增无失步收益。其优势集中在 0.64–0.79 秒四组原始配置失步的工况。0.79 秒算法轨迹仍出现切除后的频率下冲和衰减振荡，因此本比较不声称所有瞬态频率指标均优于固定参数。\n\n'
        text+='\n\n'.join(sections)+'\n\n## 实验设置与证据范围\n\n'
        text+='　　两组均从相同零状态启动，采用全过程 100 μs 积分、10 ms 控制周期和 30 秒观察期限。MAPPO 使用确定性动作、参数平滑系数 0.2，M/D 范围为各机原始值的 0.25–4 倍。控制器不接收未来切除时刻。曲线来自既有快速物理后端，此处未开展原生 OpenModelica 在线闭环复核。\n\n'
        text+='　　首次机对相角位移达到 360° 时记录失步。为显示持续振荡，两组轨迹在失步后仍继续到 30 秒，既有训练的失步终止规则保持原样。图中灰色竖线为首次失步；后续数据用于诊断，不能作为存活奖励或成功证据。\n\n'
        text+='　　本实验采用单一训练种子、固定初态和五个故障时长，不支持对随机初态、其他故障位置或永久稳定的推断。优越性结论限于本组原始固定 M/D 对照。\n\n'
        text+=f'　　冻结权重路径：`{args.checkpoint.resolve()}`。完整数据与各机指标见 [结果 JSON](five_fault_durations_mappo_comparison.json)。图形同时提供 PNG 与 SVG，原始轨迹保存于 `{folder}`。\n'
        report.write_text(text)
        dump(report.with_suffix('.json'),dict(checkpoint=str(args.checkpoint.resolve()),
            checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),environment=asdict(config),
            physics_step_s=.0001,continued_after_slip=True,comparisons=comparisons,
            implementation_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}))
        dump(status,dict(status='complete',report=str(report),finished_epoch=time.time()))
        print(report,flush=True)
    except Exception as error:
        dump(status,dict(status='error',error=str(error)));raise


if __name__=='__main__':main()
