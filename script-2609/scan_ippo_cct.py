"""冻结100800联合步IPPO，复用TD-MPC2扫描的物理条件与观测预处理。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap

from scan_tdmpc2_cct import ROOT, run_bus

CHECKPOINT=ROOT/'outputs-2609/261101/fast_om_ippo_train100800/checkpoint.pt'


class IPPOActor:
    device='cpu'

    def __init__(self):
        from vsg_bench.algorithms.ppo import IndependentPPO, PPOConfig
        from vsg_bench.ippo import FEATURES
        checkpoint=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
        self.metadata=checkpoint['metadata']
        assert self.metadata['method']=='ippo_local'
        assert self.metadata['scenario']['map_id']=='GRID118-A54'
        assert self.metadata['control_source_indices']==list(range(54))
        assert tuple(self.metadata['observation_contract']['features'])==FEATURES
        assert self.metadata['scenario']['decision_s']==.01
        self.completed_steps=checkpoint['runner_state']['completed_joint_steps']
        config=dict(self.metadata['algorithm'])
        config['hidden']=tuple(config['hidden'])
        self.algorithm=IndependentPPO(54,8,PPOConfig(**config))
        self.algorithm.policies.load_state_dict(checkpoint['policies'])
        self.algorithm.policies.eval()
        actors=[policy.actor for policy in self.algorithm.policies]
        self.params,self.buffers=stack_module_state(actors)
        self.base=actors[0]

    @torch.no_grad()
    def act(self,obs,t0=False):
        def apply(p,b,x):
            return functional_call(self.base,(p,b),(x,))
        return vmap(apply)(self.params,self.buffers,obs).tanh()

    def validate(self):
        rng=np.random.default_rng(11)
        obs=rng.normal(size=(8,54,8)).astype(np.float32)
        expected=self.algorithm.act(obs,deterministic=True)['action']
        actual=self.act(torch.from_numpy(obs.transpose(1,0,2))).numpy().transpose(1,0,2)
        np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=1e-5)
        return float(np.abs(actual-expected).max())


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--buses',type=int,nargs='+',default=list(range(1,119)))
    p.add_argument('--durations',type=float,nargs='+',default=[0.,.2,.4,.6,.8,1.2,2.,3.])
    p.add_argument('--end',type=float,default=15.)
    p.add_argument('--fault-on',type=float,default=1.)
    p.add_argument('--seed',type=int,default=11)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    sha=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    policy=IPPOActor()
    error=policy.validate()
    protocol=dict(method='ippo_local',checkpoint=str(CHECKPOINT),checkpoint_sha256=sha,
        completed_training_joint_steps=policy.completed_steps,buses=args.buses,durations=args.durations,
        end_s=args.end,fault_on_s=args.fault_on,decision_s=.01,integration_s=.001,
        policy_action='deterministic tanh(actor mean), original 54 independent actors',
        action='existing RelativeActionAdapter; smoothing0.2; baseline factors0.25..4',
        observation='same 8 local features as TD-MPC2 scan; time fractions normalized to evaluation end_s',
        training_time_scale_s=policy.metadata['observation_contract']['time_scale_s'],
        evaluation_time_scale_s=args.end,training_performed=False,
        batch_actor_max_abs_difference=error)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(f'IPPO {policy.completed_steps} joint steps; batched action error={error}',flush=True)
    records=[]
    for bus in args.buses:
        path=args.output/f'bus{bus:03}'/'ippo.json'
        rows=json.loads(path.read_text()) if path.exists() else run_bus(bus,'ippo',policy,args.durations,args)
        records.extend(rows)
        (args.output/'results.json').write_text(json.dumps(records,indent=2))
        print(f'Completed bus{bus} ippo: '+''.join('S' if r['survived'] else 'F' for r in rows),flush=True)
    assert sha==hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    (args.output/'validation.json').write_text(json.dumps(dict(completed=True,checkpoint_unchanged=True,
        records=len(records),batch_actor_error=error),indent=2))


if __name__=='__main__':
    main()
