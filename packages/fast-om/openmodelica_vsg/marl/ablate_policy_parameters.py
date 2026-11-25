"""Matched frozen-policy/static-parameter/open-loop ablation at full 100us."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .fault_env import FaultEnv,FaultConfig
from .fault_plant import FaultPlant
from .mappo import MAPPOPolicy
from .train import dump
from .build_fault import ROOT


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    status=out/'status.json';dump(status,dict(status='running',started_epoch=time.time()))
    try:
        torch.set_num_threads(1);saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        policy=MAPPOPolicy(saved['obs_dim'],saved['state_dim']);policy.load_state_dict(saved['policy']);policy.eval()
        modes=['dynamic','baseline','fixed_final','fixed_prefault','max_M','max_D','max_both','openloop']
        durations=[.5,.8,.9,.94,.95];cases=[(mode,d) for mode in modes for d in durations]
        env=FaultEnv(FaultPlant(len(cases),h=.0001),FaultConfig(**saved['environment']))
        with np.load(args.reference) as a:ref={key:a[key].copy() for key in a.files}
        commands=np.stack([np.log(ref['M']/env.plant.baseline_M)/np.log(4),np.log(ref['D']/env.plant.baseline_D)/np.log(4)],axis=-1)
        final=commands[-1];pre=commands[np.flatnonzero(ref['time']<10-1e-7)[-1]]
        fixed={'baseline':np.zeros((10,2)),'fixed_final':final,'fixed_prefault':pre,
               'max_M':np.tile([1.,0.],(10,1)),'max_D':np.tile([0.,1.],(10,1)),
               'max_both':np.ones((10,2))}
        dump(out/'parameters.json',dict(reference=str(args.reference.resolve()),reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
            fixed={name:dict(M=(env.plant.baseline_M*4**cmd[:,0]).tolist(),D=(env.plant.baseline_D*4**cmd[:,1]).tolist()) for name,cmd in fixed.items()}))
        obs,state=env.reset(durations=np.array([d for _,d in cases]));active=np.ones(len(cases),bool)
        for i,(mode,_) in enumerate(cases):
            if mode in fixed:
                # Constant parameters from t=0; do not confound with command ramp.
                env.command[i]=fixed[mode];env.M[i]=env.plant.baseline_M*4**fixed[mode][:,0];env.D[i]=env.plant.baseline_D*4**fixed[mode][:,1]
        obs,state=env.observation();records=[[] for _ in cases];ends=[None]*len(cases)
        for step in range(env.horizon):
            with torch.no_grad():actions=policy.act(torch.from_numpy(obs),torch.from_numpy(state),True)[0].numpy().astype(np.float64)
            for i,(mode,_) in enumerate(cases):
                if mode in fixed:actions[i]=fixed[mode]
                elif mode=='openloop':
                    previous=commands[step-1] if step else np.zeros((10,2))
                    actions[i]=(commands[min(step,len(commands)-1)]-.8*previous)/.2
            obs,state,_,term,_,info=env.step(actions)
            if info['invalid_transition'].any():raise RuntimeError('Invalid numerical trajectory')
            for i in np.flatnonzero(active):records[i].append(dict(time=env.state['time'][i],frequency=env.state['frequency'][i].copy(),theta=env.state['theta'][i].copy(),M=env.M[i].copy(),D=env.D[i].copy()))
            for ep in info['episodes']:
                i=ep['slot']
                if active[i]:ends[i]=ep;active[i]=False
            if not active.any():break
            ids=np.flatnonzero(term)
            if len(ids):obs,state=env.reset(ids,durations=np.array([cases[i][1] for i in ids]))
        results=[]
        for i,(mode,d) in enumerate(cases):
            a={key:np.array([row[key] for row in records[i]]) for key in records[i][0]}
            np.savez_compressed(out/f'{mode}_{d:.2f}.npz',**a)
            mask=(a['time']>=10.5)&(a['time']<=20)
            results.append(dict(mode=mode,duration=d,**ends[i],frequency2_ptp_post10p5_hz=float(np.ptp(a['frequency'][mask,1])) if mask.any() else None))
        dump(out/'results.json',dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),cases=results))
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        report=ROOT/'reports/envpool_policy_parameter_ablation.md';assets=report.parent/'envpool_policy_parameter_ablation';assets.mkdir(exist_ok=True)
        table=['| 控制方式 | 0.50 秒 | 0.80 秒 | 0.90 秒 | 0.94 秒 | 0.95 秒 |','|---|---|---|---|---|---|']
        for mode in modes:
            values=[r for r in results if r['mode']==mode]
            table.append('| '+mode+' | '+' | '.join('存活' if r['success'] else f"失步 {r['slip_s']:.3f}s" for r in values)+' |')
        figures=[]
        for d in durations:
            fig,ax=plt.subplots(figsize=(12,6))
            for mode in modes:
                with np.load(out/f'{mode}_{d:.2f}.npz') as a:ax.plot(a['time'],a['frequency'][:,1],label=mode,lw=1.2)
            ax.set(title=f'VSG2 | fault duration {d:.2f}s | full 100us physics',xlabel='Time (s)',ylabel='Frequency (Hz)',xlim=(9.8,25));ax.grid(alpha=.2);ax.legend(ncol=2)
            fig.tight_layout();name=f'fault_{d:.2f}.png';fig.savefig(assets/name,dpi=160);plt.close(fig)
            figures.append(f'## {d:.2f} 秒\n\n![VSG2 对照](envpool_policy_parameter_ablation/{name})')
        report.write_text('# 动态策略、固定参数与开环时序消融\n\n　　采用 EnvPool 课程精细评估通过至 0.94 秒的冻结权重。固定末段与故障前参数统一从该权重 0.50 秒轨迹提取，分别取末次命令与 10 秒前最后命令，各工况沿用同一组逐机参数。固定配置从回合起点应用，没有平滑爬升。\n\n'
            +'\n'.join(table)+'\n\n　　max_M、max_D、max_both 分别将相应参数设置为各机基线的四倍，其余保持基线。openloop 回放 0.50 秒策略的逐时刻控制动作，改变故障持续时间后不使用状态反馈。所有场景采用相同零状态启动、30 秒期限和全过程 100 μs 积分。失步后终止，图中曲线不补齐。\n\n'
            +'\n\n'.join(figures)+f'\n\n　　结构化结果与逐机参数位于 `{out}`。这是单一冻结策略的局部消融，固定参数仅包括所列候选，没有完成最优固定参数搜索。\n')
        dump(status,dict(status='complete',report=str(report),finished_epoch=time.time()))
    except Exception as error:dump(status,dict(status='error',error=str(error)));raise


if __name__=='__main__':main()
