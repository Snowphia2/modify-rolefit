"""CleanRL-style MAPPO training on the full-state ten-VSG EMT environment."""
from __future__ import annotations
import os
# Small dense batched matrix products suffer from large BLAS thread pools.
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .env import EnvConfig,VSGVectorEnv
from .plant import LinearPlant
from .mappo import MAPPOPolicy,MAPPORollout,PPOConfig

ROOT=Path(__file__).resolve().parents[1]

def dump(path,content):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False)+'\n'); tmp.replace(path)

def make_env(n=32, h=.0001, dt=.01):
    fractions=np.resize(np.array([3.,4.,5.]),n)
    plant=LinearPlant(n_envs=n,fractions=fractions,dt=dt,h=h)
    return VSGVectorEnv(plant,EnvConfig(decision_dt=dt,integration_dt=h))

def settling_metrics(arrays, dt, baseline_voltage, valid_end):
    """Five-second moving-window P/voltage/synchronism criteria.

    Q is not tested here. Report this explicitly rather than implying the
    previous P/Q-based experiment protocol is completely reproduced.
    """
    width=round(5/dt); one=round(1/dt); half=width//2
    n=len(arrays['time']); checked=[]
    if n<width or not valid_end:
        return {'new_equilibrium_observed':False,'settling_time_s':None,'last_window':None}
    starts=list(range(0,n-width+1,max(1,round(.1/dt))))
    if starts[-1]!=n-width:starts.append(n-width)
    for k in starts:
        f=arrays['frequency'][k:k+width]; p=arrays['power'][k:k+width]/1e6
        v=arrays['voltage'][k:k+width]; theta=arrays['theta'][k:k+width]
        relative=theta-theta[:,:1]
        metrics={
            'frequency_spread_hz':float(np.ptp(f,axis=1).max()),
            'relative_angle_drift_deg':float(np.max(np.abs(relative[-one:].mean(0)-relative[:one].mean(0)))*180/np.pi),
            'common_frequency_drift_hz':float(abs(f[half:].mean()-f[:half].mean())),
            'power_drift_mw':float(np.max(np.abs(p[half:].mean(0)-p[:half].mean(0)))),
            'power_peak_to_peak_mw':float(np.ptp(p,axis=0).max()),
            'voltage_drift_baseline_ratio':float(np.max(np.abs(v[half:].mean(0)-v[:half].mean(0))/baseline_voltage)),
            'voltage_peak_to_peak_baseline_ratio':float(np.max(np.ptp(v,axis=0)/baseline_voltage))}
        ok=(metrics['frequency_spread_hz']<.01 and metrics['relative_angle_drift_deg']<.5
            and metrics['common_frequency_drift_hz']<.005 and metrics['power_drift_mw']<5
            and metrics['power_peak_to_peak_mw']<10 and metrics['voltage_drift_baseline_ratio']<.01
            and metrics['voltage_peak_to_peak_baseline_ratio']<.02)
        checked.append((k,ok,metrics))
    failed=[j for j,item in enumerate(checked) if not item[1]]
    first=failed[-1]+1 if failed else 0
    recovery=float(arrays['time'][checked[first][0]]-20.) if first<len(checked) else None
    return {'new_equilibrium_observed':bool(checked[-1][1]),'settling_time_s':recovery,
        'last_window':checked[-1][2], 'settling_protocol':'5s windows; frequency/angle/P/voltage; Q not assessed'}


def evaluate(policy,folder:Path,h:float,dt:float,label:str):
    """Matched deterministic three-scenario evaluation with the same early stops."""
    folder.mkdir(parents=True,exist_ok=True)
    env=make_env(3,h,dt); obs,state=env.reset()
    active=np.ones(3,dtype=bool); records=[[] for _ in range(3)]; ends=[None]*3
    baseline_voltage=env.baseline['voltage'].copy()
    started=time.perf_counter()
    for step in range(env.horizon):
        if policy is None: actions=np.zeros((3,10,2))
        else:
            with torch.no_grad(): actions=policy.act(torch.from_numpy(obs),torch.from_numpy(state),True)[0].numpy()
        # Ended slots are reset for vector arithmetic but never contribute metrics.
        obs,state,reward,terminated,truncated,info=env.step(actions)
        for i in np.flatnonzero(active):
            records[i].append(dict(time=float(env.state['time'][i]),frequency=env.state['frequency'][i].copy(),
                theta=env.state['theta'][i].copy(),power=env.state['power'][i].copy(),
                voltage=env.state['voltage'][i].copy(),M=env.M[i].copy(),D=env.D[i].copy(),
                gd=float(info['raw_reward'][i]),reward=float(reward[i])))
        for ep in info['episodes']:
            i=ep['slot']
            if active[i]: ends[i]=ep; active[i]=False
        if info['invalid_transition'].any(): raise RuntimeError('Nonfinite evaluation trajectory; inspect backend')
        if not active.any(): break
        done=np.flatnonzero(terminated|truncated)
        if len(done): obs,state=env.reset(done)
    summary=[]
    for i,rows in enumerate(records):
        arrays={key:np.asarray([row[key] for row in rows]) for key in rows[0]}
        np.savez_compressed(folder/f'{label}_f{i+3}.npz',**arrays)
        freq=arrays['frequency']; spread=np.ptp(freq,axis=1)
        relative=arrays['theta']-arrays['theta'][:,:1]
        # Return to synchronism: all subsequent samples meet 0.01Hz and the final
        # qualifying tail lasts >=1s. Full power/voltage settling is reported separately.
        bad=np.flatnonzero(spread>=.01)
        k=int(bad[-1]+1) if len(bad) else 0
        sync_s=float(arrays['time'][k]-20.) if len(rows)-k>=round(1/dt) else None
        tail=min(len(rows),round(1/dt))
        stable_power=float(np.max(np.ptp(arrays['power'][-tail:],axis=0))/1e6)
        end=ends[i] or {'reason':'time_limit','steps':len(rows)}
        if end['reason'] != 'time_limit': sync_s=None
        summary.append(dict(fraction=i+3,termination=end['reason'],steps=len(rows),
            physical_end_s=float(arrays['time'][-1]),synchronism_recovery_s=sync_s,
            integrated_frequency_spread_hz_s=float(spread.sum()*dt),max_frequency_spread_hz=float(spread.max()),
            final_frequency_spread_hz=float(spread[-1]),final_bus8_kv=float(arrays['voltage'][-tail:,7].mean()/1000),
            final_power_peak_to_peak_mw=stable_power,raw_gd_return=float(arrays['gd'].sum()),
            training_return=float(arrays['reward'].sum()),
            final_mean_M=float(arrays['M'][-tail:].mean()),final_mean_D=float(arrays['D'][-tail:].mean()),
            **settling_metrics(arrays,dt,baseline_voltage[i],end['reason']=='time_limit')))
    result={'label':label,'wall_seconds':time.perf_counter()-started,'scenarios':summary}
    dump(folder/f'{label}.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--total-steps',type=int,default=100000)
    parser.add_argument('--num-envs',type=int,default=32)
    parser.add_argument('--rollout-steps',type=int,default=128)
    parser.add_argument('--integration-dt',type=float,default=.0001)
    parser.add_argument('--decision-dt',type=float,default=.01)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--output',type=Path,default=ROOT/'results/marl/mappo_100k')
    parser.add_argument('--skip-evaluation',action='store_true')
    parser.add_argument('--validation',type=Path,default=ROOT/'results/marl/validation_harmonic/h100us.json')
    args=parser.parse_args()
    if args.total_steps%args.num_envs: raise ValueError('total_steps must divide num_envs exactly')
    validation=json.loads(args.validation.read_text())
    if (validation.get('h_s') != args.integration_dt or validation.get('method') != 'harmonic_foh'
        or validation.get('horizon_s',0)<20 or {case['fraction'] for case in validation['scenarios']} != {3,4,5}
        or validation.get('plant_py_sha256') != hashlib.sha256(Path(__file__).with_name('plant.py').read_bytes()).hexdigest()
        or validation.get('manifest_sha256') != hashlib.sha256((ROOT/'build/marl_linear/manifest.json').read_bytes()).hexdigest()
        or not all(case['gate_pass'] for case in validation['scenarios'])):
        raise RuntimeError('Backend precision validation does not qualify this integration step')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'checkpoint.pt').exists(): raise FileExistsError('Output contains a checkpoint; choose another --output')
    torch.set_num_threads(1); torch.manual_seed(args.seed); np.random.seed(args.seed)
    startup=time.perf_counter(); env=make_env(args.num_envs,args.integration_dt,args.decision_dt)
    obs,state=env.reset(); policy=MAPPOPolicy(env.obs_dim,env.state_dim)
    optimizer=torch.optim.Adam(policy.parameters(),lr=3e-4,eps=1e-5)
    ppo=PPOConfig(gamma=env.config.gamma,epochs=4,minibatch_size=256,entropy_coef=.005,target_kl=.03)
    manifest={'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        'environment':asdict(env.config),'ppo':asdict(ppo),'obs_dim':env.obs_dim,'state_dim':env.state_dim,
        'step_definition':'one simultaneous 10-agent network transition; agent steps = 10 x joint steps',
        'scenario_slots':env.fractions.tolist(),'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        'startup_wall_seconds':time.perf_counter()-startup,'status':'running',
        'backend':'full_EMT_linear_plant_harmonic_FOH_nonlinear_VSG_Heun',
        'validation_file':str(args.validation),'validation_sha256':hashlib.sha256(args.validation.read_bytes()).hexdigest(),
        'matrix_manifest_sha256':hashlib.sha256((ROOT/'build/marl_linear/manifest.json').read_bytes()).hexdigest()}
    dump(args.output/'manifest.json',manifest)
    torch.save({'policy':policy.state_dict(),'joint_steps':0,'obs_dim':env.obs_dim,'state_dim':env.state_dim},args.output/'initial_checkpoint.pt')
    if not args.skip_evaluation:
        evaluate(None,args.output/'evaluation',args.integration_dt,args.decision_dt,'fixed_JD')
        evaluate(policy,args.output/'evaluation',args.integration_dt,args.decision_dt,'initial_policy')
    step_count=0;updates=0;episodes=0;started=time.perf_counter(); simulation_wall=0.;update_wall=0.
    with (args.output/'training.jsonl').open('w',buffering=1) as logfile, (args.output/'episodes.jsonl').open('w',buffering=1) as epfile:
        while step_count<args.total_steps:
            length=min(args.rollout_steps,(args.total_steps-step_count)//args.num_envs)
            buffers={k:[] for k in ('observations','states','raw_actions','logprobs','values','rewards','next_values','terminated','truncated')}
            rollout_start=time.perf_counter()
            for _ in range(length):
                ot=torch.from_numpy(obs);st=torch.from_numpy(state)
                actions,raw,logp,value=policy.act(ot,st)
                buffers['observations'].append(ot);buffers['states'].append(st)
                buffers['raw_actions'].append(raw);buffers['logprobs'].append(logp);buffers['values'].append(value)
                tick=time.perf_counter()
                next_obs,next_state,reward,terminated,truncated,info=env.step(actions.numpy())
                simulation_wall+=time.perf_counter()-tick
                if info['invalid_transition'].any():
                    dump(args.output/'invalid_transition.json',{'step':step_count,'slots':np.flatnonzero(info['invalid_transition']).tolist()})
                    raise RuntimeError('Invalid numerical transition: excluded from training; run stopped')
                buffers['rewards'].append(torch.from_numpy(reward))
                buffers['next_values'].append(policy.value(torch.from_numpy(next_state)))
                buffers['terminated'].append(torch.from_numpy(terminated))
                buffers['truncated'].append(torch.from_numpy(truncated))
                obs,state=next_obs,next_state;step_count+=args.num_envs
                for ep in info['episodes']:
                    episodes+=1;epfile.write(json.dumps({'global_step':step_count,**ep})+'\n')
                done=np.flatnonzero(terminated|truncated)
                if len(done):obs,state=env.reset(done)
            rollout=MAPPORollout(**{k:torch.stack(v) for k,v in buffers.items()})
            update_start=time.perf_counter();stats=policy.update(rollout,optimizer,ppo)
            update_wall+=time.perf_counter()-update_start;updates+=1
            wall=time.perf_counter()-started
            record=dict(joint_steps=step_count,agent_steps=step_count*10,update=updates,episodes=episodes,
                wall_seconds=wall,joint_steps_per_second=step_count/wall,simulation_wall_seconds=simulation_wall,
                update_wall_seconds=update_wall,mean_reward=float(rollout.rewards.mean()),**stats)
            logfile.write(json.dumps(record,allow_nan=False)+'\n');print(json.dumps(record),flush=True)
            torch.save({'policy':policy.state_dict(),'optimizer':optimizer.state_dict(),'joint_steps':step_count,
                'obs_dim':env.obs_dim,'state_dim':env.state_dim,'manifest':manifest},args.output/'checkpoint.pt')
            if updates % 6 == 0:
                torch.save({'policy':policy.state_dict(),'joint_steps':step_count,'obs_dim':env.obs_dim,'state_dim':env.state_dim},args.output/f'checkpoint_{step_count}.pt')
            dump(args.output/'progress.json',record)
    final_eval=None
    if not args.skip_evaluation: final_eval=evaluate(policy,args.output/'evaluation',args.integration_dt,args.decision_dt,'trained_policy')
    manifest.update(status='completed',joint_steps=step_count,agent_steps=step_count*10,
        training_wall_seconds=time.perf_counter()-started-(final_eval['wall_seconds'] if final_eval else 0),
        simulation_wall_seconds=simulation_wall,update_wall_seconds=update_wall,updates=updates,episodes=episodes)
    dump(args.output/'manifest.json',manifest)

if __name__=='__main__':main()
