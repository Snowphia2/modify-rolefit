"""Independent multi-agent PPO/SAC over real parallel EnvPool electrical grids."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from .algorithms.ppo import IndependentPPO,PPOConfig
from .algorithms.sac import IndependentSAC,SACConfig
from .independent_batch import NativeIndependentBatch
from .sampling import read_training_source
from .provenance import save_provenance
from .random_state import capture_random_state,restore_random_state


def sources():
    root=Path(__file__).resolve().parent
    names=['train_independent_batch.py','independent_batch.py','envpool_batch.py','sampling.py','features.py',
           'train.py','signals.py','controllers.py','algorithms/ppo.py','algorithms/sac.py',
           'metrics.py','checkpoint_state.py','random_state.py','../openmodelica_vsg/marl/mappo.py']
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def train(source,method: str,steps: int,output: Path,seed: int | None=None,num_envs: int | None=None,
          num_threads: int | None=None,rollout_steps: int | None=None,batch: int | None=None,
          hidden: tuple[int,...] | None=None,replay_capacity: int | None=None,
          resume: Path | None=None,preserve_rollout: bool=False):
    saved=torch.load(resume,weights_only=True,map_location='cpu') if resume else None
    options=dict(seed=seed,num_envs=num_envs,num_threads=num_threads,rollout_steps=rollout_steps,batch=batch,
        hidden=hidden,replay_capacity=replay_capacity)
    defaults=dict(seed=7,num_envs=8,num_threads=2,rollout_steps=128,batch=128,
        hidden=(256,256,256) if method=='kang_ppo_adapted' else (128,128,128,128),replay_capacity=max(steps,128))
    if saved:
        if saved['metadata']['method']!=method or saved['runner_state']['version']!=1 or saved['runner_state']['source_sha256']!=sources():
            raise ValueError('Independent native batched continuation method/version/sources differ')
        defaults=saved['metadata']['batch_runner_config']
        if any(value is not None and value!=defaults[key] for key,value in options.items()):raise ValueError('Independent batch configuration differs')
    cfg={key:defaults[key] if value is None else value for key,value in options.items()}
    for key in ['num_envs','num_threads','rollout_steps','batch','replay_capacity']:
        if type(cfg[key]) is not int or cfg[key]<1:raise ValueError('Positive batched configuration required')
    if not cfg['hidden'] or any(type(x) is not int or x<1 for x in cfg['hidden']):raise ValueError('Invalid hidden layers')
    if method not in {'kang_ppo_adapted','yang_sac_adapted'} or type(steps) is not int or steps<1 or steps%cfg['num_envs']:
        raise ValueError('Independent batch budget must be positive joint steps divisible by num_envs')
    if cfg['replay_capacity']<cfg['batch']:raise ValueError('Replay capacity must cover minibatch')
    if preserve_rollout and method!='kang_ppo_adapted':raise ValueError('Pending rollout preservation is PPO only')
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    environment=None;started=time.monotonic()
    try:
        environment=NativeIndependentBatch(source,method,cfg['num_envs'],cfg['num_threads'],cfg['seed'])
        save_provenance(output,environment.sampler.digest)
        obs=environment.observations.copy()
        algo_cfg=(PPOConfig(batch=cfg['batch'],hidden=cfg['hidden']) if method=='kang_ppo_adapted' else
                  SACConfig(batch=cfg['batch'],hidden=cfg['hidden'],capacity=cfg['replay_capacity']))
        algorithm=(IndependentPPO if method=='kang_ppo_adapted' else IndependentSAC)(environment.n_agents,obs.shape[-1],algo_cfg,cfg['seed'])
        fields=['obs','raw','logprob','value','reward','next_value','terminated','truncated','active_agents','next_active_agents']
        buffer={key:[] for key in fields};updates=[];start_steps=0
        first=environment.sampler.scenarios[0]
        metadata=dict(method=method,scenario=first.to_dict(),n_agents=environment.n_agents,
            control_source_indices=environment.physics.views[0].control_indices.tolist(),obs_dim=obs.shape[-1],
            seed=cfg['seed'],algorithm=asdict(algo_cfg),batch_runner_config=cfg,
            training_source=environment.sampler.metadata(),electrical_backend='envpool',envpool_threads=cfg['num_threads'],
            budget_unit='joint_grid_transitions_across_slots',
            SAC_collection_update_order='collect_vector_actions_then_slot_major_agent_major_add_and_update',
            SAC_updates_per_data='one_per_live_agent_transition_after_local_replay_reaches_batch')
        if saved:
            if saved['metadata']['training_source']!=environment.sampler.metadata():raise ValueError('Independent batch training source differs')
            metadata=dict(saved['metadata']);obs=environment.restore(saved['runner_state']['batch'])
            algorithm.load_training_state_dict(saved['learner_state']);updates=saved['runner_state']['updates']
            if method=='kang_ppo_adapted':
                pending=saved['runner_state']['pending_rollout']
                if set(pending)!=set(fields):raise ValueError('Independent pending fields differ')
                buffer={key:[v.cpu().numpy().copy() for v in pending[key]] for key in fields}
                lengths={len(rows) for rows in buffer.values()}
                if len(lengths)!=1 or next(iter(lengths))>=cfg['rollout_steps']:raise ValueError('Pending rollout length invalid')
            start_steps=environment.total_joint_steps;restore_random_state(saved['runner_state']['random'])
        metadata.update(requested_joint_steps=start_steps+steps,additional_joint_steps=steps,
            segment_end_behavior='preserve_pending_rollout' if preserve_rollout else 'flush_final_rollout' if method=='kang_ppo_adapted' else 'per_transition_SAC_updates')
        (output/'resolved_config.json').write_text(json.dumps(metadata,indent=2))
        for tick in range(steps//cfg['num_envs']):
            if method=='kang_ppo_adapted':
                sampled=algorithm.act(obs);action=sampled['action']
            else:
                warmup=min(cfg['num_envs'],max(0,cfg['batch']-environment.total_joint_steps))
                if warmup==0:action=algorithm.act(obs)
                elif warmup==cfg['num_envs']:action=np.random.uniform(-1,1,(cfg['num_envs'],environment.n_agents,2))
                else:action=np.concatenate([np.random.uniform(-1,1,(warmup,environment.n_agents,2)),algorithm.act(obs[warmup:])])
            successor=environment.step(action);next_obs=successor['observations']
            if method=='kang_ppo_adapted':
                next_value=algorithm.act(next_obs,deterministic=True)['value']
                record=dict(obs=obs,raw=sampled['raw'],logprob=sampled['logprob'],value=sampled['value'],
                    reward=successor['rewards'],next_value=next_value,terminated=successor['terminated'],
                    truncated=successor['truncated'],active_agents=successor['active_agents'],next_active_agents=successor['next_active_agents'])
                for key in fields:buffer[key].append(record[key].copy())
                if len(buffer['reward'])>=cfg['rollout_steps'] or (tick==steps//cfg['num_envs']-1 and not preserve_rollout):
                    updates.append(dict(joint_steps=environment.total_joint_steps,**algorithm.update({key:np.stack(rows) for key,rows in buffer.items()})))
                    for rows in buffer.values():rows.clear()
            else:
                for slot in range(cfg['num_envs']):
                    for i,agent in enumerate(algorithm.agents):
                        if not successor['active_agents'][slot,i]:continue
                        terminal=bool(successor['terminated'][slot] or not successor['next_active_agents'][slot,i])
                        agent.replay.add(obs[slot,i],action[slot,i],successor['rewards'][slot,i],next_obs[slot,i],terminal)
                        if agent.replay.size>=cfg['batch']:
                            updates.append(dict(joint_steps=environment.total_joint_steps-cfg['num_envs']+slot+1,agent=i,**agent.update()))
            obs=next_obs
            ended=np.flatnonzero(successor['terminated']|successor['truncated'])
            if len(ended):obs=environment.reset(ended)
        learner=algorithm.training_state_dict()
        checkpoint=dict(metadata=metadata,learner_state=learner,
            restoration_scope='exact_independent_multi_grid_EnvPool_and_full_learner',
            runner_state=dict(version=1,source_sha256=sources(),batch=environment.snapshot(),
                pending_rollout={key:[torch.from_numpy(v.copy()) for v in rows] for key,rows in buffer.items()} if method=='kang_ppo_adapted' else None,
                random=capture_random_state(),updates=updates))
        if method=='kang_ppo_adapted':checkpoint.update(policies=learner['policies'],optimizers=learner['optimizers'])
        else:checkpoint['agents']=learner['agents']
        torch.save(checkpoint,output/'checkpoint.pt')
        report=dict(method=method,joint_steps=environment.total_joint_steps,additional_joint_steps=steps,
            vector_steps=environment.total_joint_steps//cfg['num_envs'],num_envs=cfg['num_envs'],
            agent_steps=environment.operating_agent_steps,nominal_agent_slots=environment.total_joint_steps*environment.n_agents,
            pending_rollout_vector_steps=len(buffer['reward']) if method=='kang_ppo_adapted' else 0,
            wall_seconds=time.monotonic()-started,updates=updates,episodes=environment.episodes,
            sampled_scenarios=environment.sampler.sampled_ids,scenario_sampling_history=environment.sampler.sample_history,
            status='independent_native_multi_grid_training_execution_not_test_performance')
        (output/'training_report.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report
    except BaseException as error:
        (output/'invalid.json').write_text(json.dumps(dict(type=type(error).__name__,error=str(error)),indent=2));raise
    finally:
        if environment is not None:environment.close()


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('--method',choices=['kang_ppo_adapted','yang_sac_adapted'],required=True)
    parser.add_argument('--steps',type=int,required=True);parser.add_argument('--output',type=Path,required=True)
    for name in ['seed','num-envs','num-threads','rollout-steps','batch','replay-capacity']:parser.add_argument('--'+name,type=int)
    parser.add_argument('--hidden',type=int,nargs='+');parser.add_argument('--resume',type=Path);parser.add_argument('--preserve-rollout',action='store_true')
    options=vars(parser.parse_args());source=read_training_source(options.pop('source'))
    if options['hidden'] is not None:options['hidden']=tuple(options['hidden'])
    result=train(source,**options);print(json.dumps({key:value for key,value in result.items() if key not in {'episodes','updates','sampled_scenarios','scenario_sampling_history'}},indent=2))

if __name__=='__main__':main()
