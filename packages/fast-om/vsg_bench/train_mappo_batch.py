"""Actual multi-grid EnvPool MAPPO training with exact segmented continuation.

Budgets count joint grid transitions across all slots, not vector calls or agents.
"""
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
from .algorithms.mappo import MAPPOPolicy,MAPPORollout,PPOConfig
from .modeling import ModelingConfig,PROFILES
from .mappo_batch import NativeMAPPOBatch
from .sampling import read_training_source
from .provenance import save_provenance
from .random_state import capture_random_state,restore_random_state


def sources():
    root=Path(__file__).resolve().parent
    names=['train_mappo_batch.py','mappo_batch.py','envpool_batch.py','modeling.py','modeling_checkpoint.py',
           'sampling.py','algorithms/mappo.py','../openmodelica_vsg/marl/mappo.py','controllers.py',
           'metrics.py','signals.py','checkpoint_state.py','random_state.py']
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def train(source,method: str,steps: int,output: Path,seed: int | None=None,num_envs: int | None=None,
          num_threads: int | None=None,rollout_steps: int | None=None,batch: int | None=None,
          hidden_dim: int | None=None,information_mode: str | None=None,gamma: float | None=None,
          deviation_window_s: float | None=None,resume: Path | None=None,preserve_rollout: bool=False):
    saved=torch.load(resume,weights_only=True,map_location='cpu') if resume else None
    options=dict(seed=seed,num_envs=num_envs,num_threads=num_threads,rollout_steps=rollout_steps,batch=batch,
        hidden_dim=hidden_dim,information_mode=information_mode,gamma=gamma,deviation_window_s=deviation_window_s)
    defaults=dict(seed=7,num_envs=8,num_threads=2,rollout_steps=128,batch=128,hidden_dim=128,
        information_mode='common_causal',gamma=.99,deviation_window_s=.2)
    if saved:
        if saved['metadata']['method']!=method or saved['runner_state']['version']!=1 or saved['runner_state']['source_sha256']!=sources():
            raise ValueError('Native batched continuation method/version/sources differ')
        defaults=saved['metadata']['batch_runner_config']
        if any(value is not None and value!=defaults[key] for key,value in options.items()):raise ValueError('Native batched configuration override differs')
    config={key:defaults[key] if value is None else value for key,value in options.items()}
    for key in ['num_envs','num_threads','rollout_steps','batch','hidden_dim']:
        if type(config[key]) is not int or config[key]<1:raise ValueError('Positive native batched configuration required')
    if method not in PROFILES or type(steps) is not int or steps<1 or steps%config['num_envs']:
        raise ValueError('Native batch budgets must be positive joint-grid steps divisible by num_envs')
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(config['seed']);np.random.seed(config['seed']);random.seed(config['seed'])
    obs_kind,reward_kind=PROFILES[method]
    modeling=ModelingConfig(observation=obs_kind,reward=reward_kind,information_mode=config['information_mode'],
        gamma=config['gamma'],deviation_window_s=config['deviation_window_s'])
    environment=None;started=time.monotonic()
    try:
        environment=NativeMAPPOBatch(source,modeling,config['num_envs'],config['num_threads'],config['seed'])
        save_provenance(output,environment.sampler.digest)
        obs,state=environment.observations.copy(),environment.states.copy()
        policy=MAPPOPolicy(obs.shape[-1],state.shape[-1],environment.n_agents,config['hidden_dim'])
        optimizer=torch.optim.Adam(policy.parameters(),lr=3e-4)
        ppo=PPOConfig(gamma=config['gamma'],minibatch_size=config['batch'])
        fields=['observations','states','raw_actions','logprobs','values','rewards','next_values','terminated',
                'truncated','active_agents','operating_sources']
        buffer={name:[] for name in fields};updates=[];start_steps=0
        first=environment.sampler.scenarios[0]
        initial=hashlib.sha256()
        parameter_shapes={}
        for name,parameter in policy.named_parameters():
            initial.update(name.encode());initial.update(parameter.detach().cpu().numpy().tobytes());parameter_shapes[name]=list(parameter.shape)
        capacity=dict(parameter_count=sum(p.numel() for p in policy.parameters()),parameter_shapes=parameter_shapes,initial_parameter_sha256=initial.hexdigest())
        metadata=dict(method=method,scenario=first.to_dict(),n_agents=environment.n_agents,
            control_source_indices=environment.physics.views[0].control_indices.tolist(),
            obs_dim=obs.shape[-1],state_dim=state.shape[-1],hidden_dim=config['hidden_dim'],seed=config['seed'],
            algorithm=asdict(ppo),modeling=environment.builders[0].metadata(),batch_runner_config=config,
            electrical_backend='envpool',envpool_threads=config['num_threads'],
            budget_unit='joint_grid_transitions_across_slots',initial_parameter_sha256=initial.hexdigest(),
            architecture='shared_actor_central_team_value',training_source=environment.sampler.metadata(),
            training_source_hash=environment.sampler.digest,capacity=capacity,n_sources=environment.physics.n_sources)
        if saved:
            if saved['metadata']['training_source']!=environment.sampler.metadata():raise ValueError('Native batched training source differs')
            metadata=dict(saved['metadata'])
            obs,state=environment.restore(saved['runner_state']['batch'])
            policy.load_state_dict(saved['policy']);optimizer.load_state_dict(saved['optimizer'])
            buffer={key:[v.cpu().numpy().copy() for v in saved['runner_state']['pending_rollout'][key]] for key in fields}
            lengths={len(v) for v in buffer.values()}
            if len(lengths)!=1 or next(iter(lengths))>=config['rollout_steps']:raise ValueError('Native pending rollout length invalid')
            updates=saved['runner_state']['updates'];start_steps=environment.total_joint_steps
            restore_random_state(saved['runner_state']['random'])
        metadata.update(requested_joint_steps=start_steps+steps,additional_joint_steps=steps,
            segment_end_behavior='preserve_pending_rollout' if preserve_rollout else 'flush_final_rollout')
        (output/'resolved_config.json').write_text(json.dumps(metadata,indent=2))
        for tick in range(steps//config['num_envs']):
            action,raw,logprob,value=policy.act(torch.from_numpy(obs),torch.from_numpy(state))
            successor=environment.step(action.numpy())
            next_obs,next_state=successor['observations'],successor['states']
            next_value=policy.value(torch.from_numpy(next_state)).numpy()
            record=dict(observations=obs,states=state,raw_actions=raw.numpy(),logprobs=logprob.numpy(),
                values=value.numpy(),rewards=successor['rewards'],next_values=next_value,
                terminated=successor['terminated'],truncated=successor['truncated'],
                active_agents=successor['active_agents'],operating_sources=successor['operating_sources'])
            for key in fields:buffer[key].append(record[key].copy())
            if len(buffer['rewards'])>=config['rollout_steps'] or (tick==steps//config['num_envs']-1 and not preserve_rollout):
                rollout=MAPPORollout(**{key:torch.from_numpy(np.stack(rows)) for key,rows in buffer.items()})
                updates.append(dict(joint_steps=environment.total_joint_steps,**policy.update(rollout,optimizer,ppo)))
                for rows in buffer.values():rows.clear()
            obs,state=next_obs,next_state
            ended=np.flatnonzero(successor['terminated']|successor['truncated'])
            if len(ended):obs,state=environment.reset(ended)
        checkpoint=dict(metadata=metadata,policy=policy.state_dict(),optimizer=optimizer.state_dict(),
            restoration_scope='exact_multi_grid_EnvPool_physics_causal_histories_pending_rollout_and_learner',
            runner_state=dict(version=1,source_sha256=sources(),batch=environment.snapshot(),
                pending_rollout={key:[torch.from_numpy(v.copy()) for v in rows] for key,rows in buffer.items()},
                random=capture_random_state(),updates=updates))
        torch.save(checkpoint,output/'checkpoint.pt')
        report=dict(method=method,joint_steps=environment.total_joint_steps,additional_joint_steps=steps,
            vector_steps=environment.total_joint_steps//config['num_envs'],num_envs=config['num_envs'],
            agent_steps=environment.operating_agent_steps,nominal_agent_slots=environment.total_joint_steps*environment.n_agents,
            pending_rollout_vector_steps=len(buffer['rewards']),wall_seconds=time.monotonic()-started,
            updates=updates,episodes=environment.episodes,sampled_scenarios=environment.sampler.sampled_ids,
            scenario_sampling_history=environment.sampler.sample_history,
            status='native_multi_grid_training_execution_not_test_performance')
        (output/'training_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        return report
    except BaseException as error:
        (output/'invalid.json').write_text(json.dumps(dict(type=type(error).__name__,error=str(error)),indent=2));raise
    finally:
        if environment is not None:environment.close()


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('--method',choices=list(PROFILES),required=True)
    parser.add_argument('--steps',type=int,required=True);parser.add_argument('--output',type=Path,required=True)
    for flag in ['seed','num-envs','num-threads','rollout-steps','batch','hidden-dim']:parser.add_argument('--'+flag,type=int)
    parser.add_argument('--resume',type=Path);parser.add_argument('--preserve-rollout',action='store_true')
    parser.add_argument('--information-mode',choices=['legacy','common_causal'])
    parser.add_argument('--gamma',type=float);parser.add_argument('--deviation-window-s',type=float)
    args=vars(parser.parse_args());source=read_training_source(args.pop('source'))
    result=train(source,**args);print(json.dumps({k:v for k,v in result.items() if k not in {'episodes','updates','sampled_scenarios','scenario_sampling_history'}},indent=2))

if __name__=='__main__':main()
