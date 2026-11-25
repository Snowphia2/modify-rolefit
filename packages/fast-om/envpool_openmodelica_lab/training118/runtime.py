"""EnvPool adapter and immutable backend provenance for IEEE118 training."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

LAB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LAB/'vendor/envpool'),str(LAB/'native')]
from adapter import NativeVectorEnv
from openmodelica_vsg.ieee118.network import dump
from .mappo import MAPPOPolicy


def fingerprints():
    sources=list((LAB/'training118').glob('*.py'))+list((LAB/'native/envpool/openmodelica').glob('*.h'))
    sources += [LAB/'native/adapter.py',LAB/'artifacts/fault118_69.bin']
    sources += list((LAB/'vendor/envpool/envpool/openmodelica').glob('*.so'))
    return {str(p.relative_to(LAB)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}


def make_env(count,threads,h=.001):
    env=NativeVectorEnv('VSG118Fault-v0',count,num_threads=threads,h=h,dt=.01,
                        horizon_s=30.,survival_only=False,gamma=.9995)
    assert (env.ng,env.obs_dim,env.state_dim)==(54,65,594)
    return env


def evaluate(policy,folder,durations,h=.001,threads=24,label='policy'):
    folder.mkdir(parents=True,exist_ok=True)
    env=make_env(len(durations),min(threads,len(durations)),h)
    try:
        obs,state=env.reset(durations=durations);active=np.ones(env.n,bool);ends=[None]*env.n
        for _ in range(3000):
            actions=np.zeros((env.n,54,2),np.float32) if policy is None else policy.act(torch.from_numpy(obs),torch.from_numpy(state),True)[0].numpy()
            obs,state,_,term,trunc,info=env.step(actions)
            if info['invalid_transition'].any():raise FloatingPointError('Invalid evaluation trajectory')
            for ep in info['episodes']:
                i=ep['slot']
                if active[i]:ends[i]=ep;active[i]=False
            if not active.any():break
            ids=np.flatnonzero(term|trunc)
            if len(ids):obs,state=env.reset(ids,durations=np.asarray(durations)[ids])
        if any(ep is None for ep in ends):raise RuntimeError('Evaluation horizon incomplete')
        frontier=0.
        for row in sorted(ends,key=lambda x:x['duration_s']):
            if not row['success']:break
            frontier=row['duration_s']
        result=dict(h_s=h,scenarios=ends,grid_frontier_s=frontier,full_pass=all(ep['success'] for ep in ends))
        dump(folder/f'{label}.json',result)
        print(json.dumps(dict(evaluation=label,h=h,frontier_s=frontier,failed=[ep['duration_s'] for ep in ends if not ep['success']])),flush=True)
        return result
    finally:env.close()
