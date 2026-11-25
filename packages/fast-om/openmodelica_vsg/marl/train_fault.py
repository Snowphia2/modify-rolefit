"""Train shared-actor MAPPO on validated ten-VSG fault survival episodes."""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .fault_plant import FaultPlant
from .fault_env import FaultEnv,FaultConfig,recovery_metrics,recovered
from .mappo import MAPPOPolicy,MAPPORollout,PPOConfig
from .validate_fault import fingerprints
from .train import dump,ROOT

DURATIONS=[0.,.3,.59,.7,.8]

def evaluate(policy,folder,h=.001,label='policy',fixed=None,
             durations=None,config=None):
    folder.mkdir(parents=True,exist_ok=True)
    durations=list(DURATIONS if durations is None else durations)
    plant=FaultPlant(len(durations),h=h); env=FaultEnv(plant,config or FaultConfig())
    obs,state=env.reset(durations=durations); active=np.ones(env.n,dtype=bool)
    records=[[] for _ in durations]; ends=[None]*env.n; start=time.perf_counter()
    for _ in range(env.horizon):
        if fixed is not None: actions=np.broadcast_to(fixed,(env.n,10,2))
        elif policy is None: actions=np.zeros((env.n,10,2))
        else:
            with torch.no_grad(): actions=policy.act(torch.from_numpy(obs),torch.from_numpy(state),True)[0].numpy()
        obs,state,r,term,trunc,info=env.step(actions)
        if info['invalid_transition'].any(): raise RuntimeError('Numerical failure during evaluation')
        for i in np.flatnonzero(active):
            records[i].append({k:env.state[k][i].copy() for k in env.state}|dict(M=env.M[i].copy(),D=env.D[i].copy(),reward=r[i]))
        for ep in info['episodes']:
            if active[ep['slot']]: ends[ep['slot']]=ep; active[ep['slot']]=False
        if not active.any(): break
        ids=np.flatnonzero(term)
        if len(ids): obs,state=env.reset(ids,durations=np.array(durations)[ids])
    summaries=[]
    for i,rows in enumerate(records):
        arrays={k:np.array([row[k] for row in rows]) for k in rows[0]}
        np.savez_compressed(folder/f'{label}_duration{durations[i]}.npz',**arrays)
        width=round(env.config.window_s/plant.dt)+1; recovery=None
        if ends[i]['success'] and not env.config.survival_only:
            # Earliest end of a qualifying window after all subsequent windows
            # also qualify. Full 2s evidence is required after contact opening.
            final_clear=max(ends[i]['actual_open_s']) if durations[i]>0 else 0.
            last_failed=0
            for end in range(width,len(rows)+1):
                metrics=recovery_metrics(arrays['frequency'][end-width:end],arrays['theta'][end-width:end])
                if not recovered(metrics,env.config) or arrays['time'][end-width]<final_clear: last_failed=end
            if last_failed<len(rows): recovery=float(arrays['time'][max(width,last_failed+1)-1]-final_clear)
        summaries.append({**ends[i],'recovery_after_clear_s':recovery,'max_frequency_spread_hz':float(np.ptp(arrays['frequency'],axis=1).max()),
                          'M_min':arrays['M'].min(0).tolist(),'M_max':arrays['M'].max(0).tolist(),
                          'D_min':arrays['D'].min(0).tolist(),'D_max':arrays['D'].max(0).tolist()})
    result=dict(label=label,scenarios=summaries,wall_s=time.perf_counter()-start)
    dump(folder/f'{label}.json',result); print(json.dumps({'evaluation':label,'outcomes':[(s['duration_s'],s['reason']) for s in summaries]}),flush=True)
    return result

def curriculum_durations(values):
    values=[float(v) for v in values]
    if not values or any(not np.isfinite(v) or v<=0 for v in values) or any(b<=a for a,b in zip(values,values[1:])):
        raise ValueError('Curriculum durations must be positive, finite and strictly increasing')
    return values


def duration_grid(low: float, high: float, step: float) -> list[float]:
    if not all(np.isfinite([low,high,step])) or low<=0 or high<low or step<=0:
        raise ValueError('Invalid evaluation duration grid')
    count=round((high-low)/step)
    if not np.isclose(low+count*step,high,rtol=0,atol=1e-10):
        raise ValueError('Grid endpoint must align with step')
    return [round(low+i*step,10) for i in range(count+1)]


def sample_duration_range(rng, bounds, count):
    # Uniform on the 100us source breaker command clock, including endpoints.
    low,high=bounds
    if not np.isfinite([low,high]).all() or low<0 or high<=low:
        raise ValueError('Duration range must be finite, positive and increasing')
    ticks=np.rint(np.asarray(bounds)*10000).astype(int)
    if not np.allclose(ticks/10000,bounds,rtol=0,atol=1e-10):
        raise ValueError('Duration bounds must align with the 100us clock')
    return rng.integers(ticks[0],ticks[1]+1,size=count)/10000.


def cumulative_training_steps(checkpoint_path: Path, seen=None) -> int:
    path=checkpoint_path.resolve()
    seen=set() if seen is None else seen
    if path in seen:raise ValueError('Cyclic checkpoint lineage')
    seen.add(path)
    manifest_path=path.parent/'manifest.json'
    if manifest_path.exists():
        metadata=json.loads(manifest_path.read_text())
        parent=metadata.get('args',{}).get('resume')
        steps=metadata.get('joint_steps',metadata.get('completed_update_joint_steps',0))
        if steps and metadata.get('status')=='completed':
            return int(steps)+(cumulative_training_steps(Path(parent),seen) if parent else 0)
    saved=torch.load(path,map_location='cpu',weights_only=False)
    return int(saved.get('cumulative_joint_steps',saved.get('joint_steps',0)))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--total-steps',type=int,default=300000)
    p.add_argument('--ordered-curriculum',action='store_true',help='Learn 0.3, 0.4, 0.5, 0.6 seconds in order')
    p.add_argument('--curriculum-durations',type=float,nargs='+',default=[.3,.4,.5,.6])
    p.add_argument('--retention-durations',type=float,nargs='*',default=[])
    p.add_argument('--duration-range',type=float,nargs=2,metavar=('LOW','HIGH'))
    p.add_argument('--eval-grid',type=float,nargs=3,metavar=('LOW','HIGH','STEP'))
    p.add_argument('--horizon',type=float,default=20.)
    p.add_argument('--survival-only',action='store_true',help='Penalize only physical pole slip; no terminal recovery threshold')
    p.add_argument('--skip-comparators',action='store_true')
    p.add_argument('--stop-on-grid-pass',action='store_true',help='Finish after two consecutive full-grid passes')
    p.add_argument('--stage-min-steps',type=int,default=98304)
    p.add_argument('--evaluation-every',type=int,default=8)
    p.add_argument('--num-envs',type=int,default=24); p.add_argument('--rollout-steps',type=int,default=512)
    p.add_argument('--n-minibatch',type=int,default=None,help='Split each complete rollout into this many minibatches; default keeps 512 transitions per minibatch')
    p.add_argument('--envpool',action='store_true',help='Use the isolated C++ VSG39Fault environment for sampling')
    p.add_argument('--envpool-threads',type=int,default=16)
    p.add_argument('--initial-log-std',type=float,default=-2.); p.add_argument('--seed',type=int,default=7); p.add_argument('--h',type=float,default=.001)
    p.add_argument('--output',type=Path,default=ROOT/'results/marl_fault/mappo_seed7')
    p.add_argument('--short-curriculum',action='store_true',help='Start with calibrated 0.1/0.15s successes and 0.2/0.3s boundary cases'); p.add_argument('--resume',type=Path); p.add_argument('--validation',type=Path,default=ROOT/'results/marl_fault/validation/h0.001.json')
    args=p.parse_args()
    batch_size=args.num_envs*args.rollout_steps
    if args.n_minibatch is not None and (args.n_minibatch<=0 or batch_size%args.n_minibatch):
        raise ValueError('n-minibatch must be positive and divide the complete rollout')
    if args.duration_range and (args.ordered_curriculum or args.short_curriculum):
        raise ValueError('Random interval training and fixed curricula are mutually exclusive')
    if args.duration_range:sample_duration_range(np.random.default_rng(0),args.duration_range,1)
    valid=json.loads(args.validation.read_text())
    if not valid['gate_pass'] or valid['h_s']!=args.h or valid['source_hashes']!=fingerprints(): raise RuntimeError('Fault precision gate does not qualify source or integration step')
    if args.total_steps%args.num_envs: raise ValueError('Budget must divide num-envs')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'manifest.json').exists(): raise FileExistsError('Use a new output directory')
    torch.set_num_threads(1); torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
    if args.total_steps<=0 or args.num_envs<=0 or args.evaluation_every<=0 or args.stage_min_steps<0 or args.horizon<=0:
        raise ValueError('Budgets, environment count, evaluation period and horizon must be positive')
    config=FaultConfig(horizon_s=args.horizon,survival_only=args.survival_only)
    ordered_durations=curriculum_durations(args.curriculum_durations)
    retention=curriculum_durations(args.retention_durations) if args.retention_durations else []
    eval_durations=sorted(set([0.]+retention+ordered_durations)) if args.ordered_curriculum else DURATIONS
    if args.eval_grid:eval_durations=sorted(set([0.]+retention+duration_grid(*args.eval_grid)))
    if args.envpool:
        import sys
        lab=ROOT.parent/'envpool_openmodelica_lab'
        sys.path[:0]=[str(lab/'vendor/envpool'),str(lab/'native')]
        from adapter import NativeVectorEnv
        env=NativeVectorEnv('VSG39Fault-v0',args.num_envs,args.envpool_threads,h=args.h,horizon_s=args.horizon,survival_only=args.survival_only)
        env.config=config
    else:env=FaultEnv(FaultPlant(args.num_envs,h=args.h),config)
    initial_durations=[0.,.1,.15,.2,.3] if args.short_curriculum else [0.,.3,.59,.7]
    if args.ordered_curriculum: initial_durations=[ordered_durations[0]]
    initial_samples=sample_duration_range(rng,args.duration_range,args.num_envs) if args.duration_range else rng.choice(initial_durations,args.num_envs)
    obs,state=env.reset(durations=initial_samples)
    policy=MAPPOPolicy(env.obs_dim,env.state_dim)
    with torch.no_grad(): policy.actor[-1].weight.zero_(); policy.actor[-1].bias.zero_(); policy.log_std.fill_(args.initial_log_std)
    optimizer=torch.optim.Adam(policy.parameters(),lr=3e-4,eps=1e-5)
    if args.resume:
        checkpoint=torch.load(args.resume,map_location='cpu',weights_only=False)
        if checkpoint.get('environment')!=asdict(config): raise ValueError('Resume environment configuration differs')
        policy.load_state_dict(checkpoint['policy']); optimizer.load_state_dict(checkpoint['optimizer'])
    ppo=PPOConfig(gamma=env.config.gamma,gae_lambda=.995,epochs=4,minibatch_size=batch_size//args.n_minibatch if args.n_minibatch is not None else 512,entropy_coef=.001,target_kl=.03)
    manifest=dict(status='running',args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  environment=asdict(env.config),ppo=asdict(ppo),source_hashes=fingerprints(),
                  implementation_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*fault*.py')},
                  scope='zero-state startup, fixed bus31 ground fault at t=10; '+('pure physical survival' if config.survival_only else 'engineering recovery thresholds')+'; single training seed',
                  obs_dim=env.obs_dim,state_dim=env.state_dim,evaluation_durations=eval_durations,
                  resume_sha256=hashlib.sha256(args.resume.read_bytes()).hexdigest() if args.resume else None,
                  previous_joint_steps=cumulative_training_steps(args.resume) if args.resume else 0)
    dump(args.output/'manifest.json',manifest)
    if args.envpool:
        lab=ROOT.parent/'envpool_openmodelica_lab'
        manifest['envpool_hashes']={str(path.relative_to(lab)):hashlib.sha256(path.read_bytes()).hexdigest() for path in [lab/'native/adapter.py',lab/'artifacts/fault39_h0.001.bin',*list((lab/'vendor/envpool/envpool/openmodelica').glob('*.so'))]}
        dump(args.output/'manifest.json',manifest)
    torch.save({'policy':policy.state_dict(),'obs_dim':env.obs_dim,'state_dim':env.state_dim,'environment':asdict(config),'evaluation_durations':eval_durations},args.output/'initial.pt')
    if not args.skip_comparators:
        evaluate(None,args.output/'evaluation',args.h,'baseline',durations=eval_durations,config=config)
    # Matched fixed-control comparator: within the same 4x envelope and smoothing.
    fixed=np.zeros((10,2)); fixed[:,1]=1.
    if not args.skip_comparators:
        evaluate(None,args.output/'evaluation',args.h,'fixed_high_D',fixed=fixed,durations=eval_durations,config=config)
    if not args.skip_comparators:
        evaluate(policy,args.output/'evaluation',args.h,'initial',durations=eval_durations,config=config)
    stage_steps=0; pass_streak=0; slot_stages=np.zeros(args.num_envs,dtype=int)
    progression=[]
    count=0; update=0; episodes=0; stage=0; start=time.perf_counter(); best=-1
    with (args.output/'training.jsonl').open('w',buffering=1) as log,(args.output/'episodes.jsonl').open('w',buffering=1) as epfile:
        while count<args.total_steps:
            length=min(args.rollout_steps,(args.total_steps-count)//args.num_envs)
            buffers={k:[] for k in ('observations','states','raw_actions','logprobs','values','rewards','next_values','terminated','truncated')}
            for _ in range(length):
                ot=torch.from_numpy(obs); st=torch.from_numpy(state)
                actions,raw,lp,value=policy.act(ot,st)
                buffers['observations'].append(ot); buffers['states'].append(st)
                buffers['raw_actions'].append(raw); buffers['logprobs'].append(lp); buffers['values'].append(value)
                obs,state,r,term,trunc,info=env.step(actions.numpy())
                if info['invalid_transition'].any():
                    np.savez_compressed(args.output/'invalid_state.npz',x=env.plant.x,theta=env.plant.theta,omega=env.plant.delta_omega)
                    dump(args.output/'invalid.json',dict(step=count,slots=np.flatnonzero(info['invalid_transition']).tolist()))
                    raise RuntimeError('Invalid numerical trajectory excluded from PPO')
                buffers['rewards'].append(torch.from_numpy(r)); buffers['next_values'].append(policy.value(torch.from_numpy(state)))
                buffers['terminated'].append(torch.from_numpy(term)); buffers['truncated'].append(torch.from_numpy(trunc))
                count+=args.num_envs
                stage_steps+=int(np.sum(slot_stages==stage))
                for ep in info['episodes']: episodes+=1; epfile.write(json.dumps(dict(global_step=count,stage=int(slot_stages[ep['slot']]) if args.ordered_curriculum else stage,**ep))+'\n')
                ids=np.flatnonzero(term)
                if len(ids):
                    distribution=([0.,.1,.15,.2,.3] if stage==0 else [0.,.3,.59,.7] if stage==1 else [0.,.59,.7,.7,.7]) if args.short_curriculum else ([0.,.3,.59,.7] if stage==0 else [0.,.59,.7,.7,.7])
                    if args.ordered_curriculum:
                        distribution=[ordered_durations[stage]]
                        slot_stages[ids]=stage
                    samples=sample_duration_range(rng,args.duration_range,len(ids)) if args.duration_range else rng.choice(distribution,len(ids))
                    obs,state=env.reset(ids,durations=samples)
            rollout=MAPPORollout(**{k:torch.stack(v) for k,v in buffers.items()})
            stats=policy.update(rollout,optimizer,ppo); update+=1
            record=dict(joint_steps=count,agent_steps=count*10,update=update,episodes=episodes,stage=stage,
                        stage_steps=stage_steps,stage_duration_s=ordered_durations[stage] if args.ordered_curriculum else None,wall_s=time.perf_counter()-start,steps_per_s=count/(time.perf_counter()-start),mean_reward=float(rollout.rewards.mean()),**stats)
            log.write(json.dumps(record)+'\n'); print(json.dumps(record),flush=True); dump(args.output/'progress.json',record)
            checkpoint=dict(policy=policy.state_dict(),optimizer=optimizer.state_dict(),joint_steps=count,cumulative_joint_steps=manifest['previous_joint_steps']+count,obs_dim=env.obs_dim,state_dim=env.state_dim,environment=asdict(config),evaluation_durations=eval_durations)
            torch.save(checkpoint,args.output/'checkpoint.pt')
            if update%args.evaluation_every==0:
                result=evaluate(policy,args.output/'evaluation',args.h,f'step{count}',durations=eval_durations,config=config)
                easy=[s for s in result['scenarios'] if s['duration_s'] in (0.,.3,.59)]
                if args.duration_range:
                    pass_streak=pass_streak+1 if all(s['success'] for s in result['scenarios']) else 0
                elif args.ordered_curriculum:
                    required=[s for s in result['scenarios'] if s['duration_s']<=ordered_durations[stage]]
                    passed=all(s['success'] for s in required)
                    pass_streak=pass_streak+1 if passed else 0
                    if pass_streak>=2 and stage_steps>=args.stage_min_steps and stage<len(ordered_durations)-1:
                        progression.append(dict(global_step=count,from_stage=stage,to_stage=stage+1,from_duration_s=ordered_durations[stage],to_duration_s=ordered_durations[stage+1],stage_steps=stage_steps,pass_streak=pass_streak))
                        stage+=1;stage_steps=0;pass_streak=0
                        dump(args.output/'curriculum.json',progression)
                        print(json.dumps({'curriculum_advance':progression[-1]}),flush=True)
                elif args.short_curriculum:
                    if all(s['success'] for s in easy): stage=2
                    elif result['scenarios'][0]['success'] and result['scenarios'][1]['success']: stage=max(stage,1)
                elif all(s['success'] for s in easy): stage=1
                score=sum(s['success'] for s in result['scenarios'])
                if score>best: best=score; torch.save(checkpoint,args.output/'best.pt')
                if args.stop_on_grid_pass and args.duration_range and pass_streak>=2:
                    print(json.dumps({'early_finish':'two consecutive full-grid passes','joint_steps':count}),flush=True)
                    break
        result=evaluate(policy,args.output/'evaluation',args.h,'trained',durations=eval_durations,config=config)
    manifest.update(status='completed',joint_steps=count,agent_steps=count*10,episodes=episodes,wall_s=time.perf_counter()-start,final_stage=stage,curriculum_progression=progression,final_stage_steps=stage_steps,cumulative_joint_steps=manifest['previous_joint_steps']+count,finish_reason='full_grid_pass' if count<args.total_steps else 'budget_complete')
    dump(args.output/'manifest.json',manifest)
    if args.envpool:env.close()
if __name__=='__main__':main()
