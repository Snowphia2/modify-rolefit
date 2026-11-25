"""IEEE118逐母线短路持续时间扫描：固定M/D与冻结TD-MPC2。"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
from typing import Any, cast

import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
from torch.func import functional_call, stack_module_state, vmap

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT/'outputs-2609/261104/tdmpc2_feasibility/upstream'
CHECKPOINT = ROOT/'outputs-2609/261104/tdmpc2_ieee118_native_probe'
sys.path[:0] = [str(UPSTREAM/'tdmpc2'), str(ROOT/'packages/fast-om')]


def load_models(count=54):
    from common.parser import cfg_to_dataclass
    spec = importlib.util.spec_from_file_location('cct_official_tdmpc2', UPSTREAM/'tdmpc2/tdmpc2.py')
    assert spec is not None and spec.loader is not None
    module = cast(Any, importlib.util.module_from_spec(spec))
    spec.loader.exec_module(module)
    config = OmegaConf.load(UPSTREAM/'tdmpc2/config.yaml')
    assert isinstance(config, DictConfig)
    values = dict(task='ieee118-local-probe', obs='state', multitask=False, task_dim=0,
        obs_shape={'state': [8]}, action_dim=2, episode_length=100,
        horizon=3, batch_size=4, num_samples=64, num_elites=8, num_pi_trajs=8,
        iterations=2, num_q=2, latent_dim=128, mlp_dim=128, enc_dim=128,
        compile=False, episodic=False, bin_size=.2, seed=11)
    for key, value in values.items():
        config[key] = value
    models = []
    with contextlib.redirect_stdout(io.StringIO()):
        for agent in range(count):
            model = module.TDMPC2(cfg_to_dataclass(config))
            model.load(CHECKPOINT/f'agent{agent:02}.pt')
            models.append(model)
    return models


class WorldCall(torch.nn.Module):
    slots: int

    def __init__(self, model: Any, slots: int=1):
        super().__init__()
        self.world = model.model
        object.__setattr__(self,'slots',slots)

    def forward(self, op, z, a):
        from common import math
        if op == 'encode':
            return self.world.encode(z, None)
        if op == 'next':
            return self.world.next(z, a, None)
        if op == 'reward':
            return math.two_hot_inv(self.world.reward(z, a, None), self.world.cfg)
        if op == 'pi':
            mean,log_std=self.world._pi(z).chunk(2,dim=-1)
            log_std=math.log_std(log_std,self.world.log_std_min,self.world.log_std_dif)
            samples=mean.shape[0]//self.slots
            eps=torch.randn_like(mean[:samples]).repeat(self.slots,1)
            return (mean+eps*log_std.exp()).tanh()
        return self.world.Q(z, a, None, return_type='avg')


class BatchPlanner:
    """原MPPI计算增加独立设备、独立回合批维；无权重共享。"""
    def __init__(self, models, slots):
        self.cfg = models[0].cfg
        self.discount = models[0].discount
        wrappers = [WorldCall(m,slots) for m in models]
        self.params, self.buffers = stack_module_state(wrappers)
        self.base = wrappers[0]
        self.agents, self.slots = len(models), slots
        self.previous = torch.zeros(self.agents, slots, self.cfg.horizon, 2, device='cuda')
        self.graph_enabled=False

    def enable_cuda_graph(self):
        self.graph_input = torch.zeros(self.agents,self.slots,8,device='cuda')
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._act(self.graph_input,t0=False)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.graph_output=self._act(self.graph_input,t0=False)
        self.graph_enabled=True

    def act(self,obs,t0=False):
        return self.graph_act(obs,t0) if self.graph_enabled else self._act(obs,t0)

    @torch.no_grad()
    def graph_act(self,obs,t0=False):
        self.graph_input.copy_(obs)
        if t0:
            self.previous.zero_()
        self.graph.replay()
        return self.graph_output

    def call(self, op, z, a=None):
        if a is None:
            a = z.new_zeros((*z.shape[:-1], 2))
        def apply(p, b, zz, aa):
            return functional_call(self.base, (p, b), (op, zz, aa))
        return vmap(apply, randomness='different')(self.params, self.buffers, z, a)

    @torch.no_grad()
    def _act(self, obs, t0=False):
        c, n, e = self.cfg, self.agents, self.slots
        z0 = self.call('encode', obs)
        def expand(z, samples):
            return z[:, :, None].expand(n, e, samples, c.latent_dim).reshape(n, e*samples, c.latent_dim)
        pi_actions = []
        zp = expand(z0, c.num_pi_trajs)
        for _ in range(c.horizon):
            ap = self.call('pi', zp)
            pi_actions.append(ap.reshape(n, e, c.num_pi_trajs, 2))
            if len(pi_actions) < c.horizon:
                zp = self.call('next', zp, ap)
        pi = torch.stack(pi_actions, dim=2)
        mean = torch.zeros_like(self.previous)
        if not t0:
            mean[:, :, :-1] = self.previous[:, :, 1:]
        std = torch.full_like(mean, c.max_std)
        actions = torch.empty(n, e, c.horizon, c.num_samples, 2, device='cuda')
        actions[:, :, :, :c.num_pi_trajs] = pi
        for _ in range(c.iterations):
            noise = torch.randn(n, 1, c.horizon, c.num_samples-c.num_pi_trajs, 2, device='cuda')
            actions[:, :, :, c.num_pi_trajs:] = (mean.unsqueeze(3)+std.unsqueeze(3)*noise).clamp(-1, 1)
            z = expand(z0, c.num_samples)
            value = torch.zeros(n, e*c.num_samples, 1, device='cuda')
            discount = 1.
            for t in range(c.horizon):
                a = actions[:, :, t].reshape(n, e*c.num_samples, 2)
                value += discount*self.call('reward', z, a)
                z = self.call('next', z, a)
                discount *= self.discount
            value += discount*self.call('Q', z, self.call('pi', z))
            value = value.reshape(n, e, c.num_samples).nan_to_num(0)
            idx = torch.topk(value, c.num_elites, dim=2).indices
            elite = actions.gather(3, idx[:, :, None, :, None].expand(n,e,c.horizon,c.num_elites,2))
            elite_value = value.gather(2, idx)
            score = (c.temperature*(elite_value-elite_value.max(2,keepdim=True).values)).exp()
            score = score/score.sum(2,keepdim=True)
            weights = score[:, :, None, :, None]
            mean = (weights*elite).sum(3)/(weights.sum(3)+1e-9)
            std = ((weights*(elite-mean.unsqueeze(3))**2).sum(3)/(weights.sum(3)+1e-9)).sqrt().clamp(c.min_std,c.max_std)
        # Same elite categorical sampling as official eval_mode=True.
        logits = score.log()-torch.empty_like(score[:, :1]).exponential_().log()
        selected = logits.argmax(2)
        result = elite[:, :, 0].gather(2, selected[:, :, None, None].expand(n,e,1,2)).squeeze(2)
        self.previous.copy_(mean)
        return result.clamp(-1,1)


def validate_batch(models):
    """逐操作对照官方模型；相同随机种子核对单回合完整规划。"""
    batch = BatchPlanner(models[:1], 1)
    obs = torch.tensor([[[.02, -.03, .4, 1., 0., 0., .1, .9]]], device='cuda')
    z = batch.call('encode', obs)
    a = torch.tensor([[[.2, -.1]]], device='cuda')
    differences = {}
    with torch.no_grad():
        for op in ['encode','next','reward','Q']:
            x = obs if op == 'encode' else z
            torch.manual_seed(101)
            direct = WorldCall(models[0])(op, x[0], a[0])
            torch.manual_seed(101)
            vector = batch.call(op, x, a)[0]
            differences[op] = float((direct-vector).abs().max())
            torch.testing.assert_close(direct, vector, atol=1e-5, rtol=1e-5)
        torch.manual_seed(701)
        direct_action = models[0].act(obs[0,0].cpu(), t0=True, eval_mode=True)
        torch.manual_seed(701)
        vector_action = batch.act(obs, t0=True)[0,0].cpu()
        differences['complete_planner_action'] = float((direct_action-vector_action).abs().max())
        torch.testing.assert_close(direct_action, vector_action, atol=2e-4, rtol=2e-4)
    return differences


def run_bus(bus, method, planner, durations, args):
    from vsg_bench.backends import ElectricalBackend
    from vsg_bench.controllers import RelativeActionAdapter
    from vsg_bench.ippo import local_observations
    from vsg_bench.specs import EventSpec, ScenarioSpec, TaskSpec
    n = len(durations)
    spec = ScenarioSpec(f'cct_bus{bus}', 'GRID118-A54',
        (EventSpec('fault', 'three_phase_ground_fault', bus, args.fault_on, args.fault_on+max(durations)),),
        TaskSpec(mode='survival', end_s=args.end, confirmation_s=.2), integration_s=.001, decision_s=.01)
    start = time.monotonic()
    backend = ElectricalBackend(spec, n_envs=n)
    backend.plant.reset(durations=np.array(durations))
    signals = backend._meters(backend.plant.observe())
    adapter = RelativeActionAdapter(backend.baseline,n)
    obs, _ = local_observations(signals,None,adapter.command,args.end,60.,22000.)
    planner = planner if method!='fixed' else None
    history = {k: [] for k in ['time','frequency','theta','parameters']}
    initial_theta = signals['theta'].copy()
    failed_sources = np.zeros((n,54),bool)
    torch.manual_seed(args.seed)
    for step in range(round(args.end/.01)):
        if planner:
            action = planner.act(torch.tensor(obs.transpose(1,0,2),device=getattr(planner,'device','cuda')),
                                 t0=step==0).cpu().numpy().transpose(1,0,2)
            params = adapter.apply(action)
        else:
            params = np.broadcast_to(backend.baseline,(n,54,2)).copy()
        successor = backend.advance(params)
        obs, _ = local_observations(successor, signals, adapter.command,args.end,60.,22000.)
        signals = successor
        displacement = signals['theta']-initial_theta
        centered = displacement-np.median(displacement,axis=1,keepdims=True)
        failed_sources |= np.abs(centered)>=np.pi
        for k in ['time','frequency','theta']:
            history[k].append(signals[k].copy())
        history['parameters'].append(params.copy())
        if step % 200 == 0:
            print(f'bus={bus} {method} t={signals["time"][0]:.2f} wall={time.monotonic()-start:.1f}s',flush=True)
        if np.all(backend.plant.first_slip>=0):
            break
    traces={k:np.asarray(v) for k,v in history.items()}
    folder=args.output/f'bus{bus:03}'
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f'{method}_trajectories.npz', **traces,
        durations=durations, initial_theta=initial_theta, actual_open=backend.plant.actual_open,
        first_slip=backend.plant.first_slip, failed_sources=failed_sources)
    records=[]
    for slot,duration in enumerate(durations):
        slip=float(backend.plant.first_slip[slot])
        opened=backend.plant.actual_open[slot].tolist()
        cleared=duration==0 or min(opened)>=0
        records.append(dict(bus=bus,method=method,duration=duration,survived=slip<0 and cleared,
            first_slip_s=slip if slip>=0 else None,actual_open_s=opened,
            max_frequency_error_hz=float(np.abs(traces['frequency'][:,slot]-60).max()),
            observed_end_s=float(signals['time'][slot]),
            source_bus_ids=(backend.plant.circuit.gen_buses+1).tolist(),
            affected_source_buses=(backend.plant.circuit.gen_buses[failed_sources[slot]]+1).tolist()))
    (folder/f'{method}.json').write_text(json.dumps(records,indent=2))
    return records


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--buses',type=int,nargs='+',default=list(range(1,119)))
    p.add_argument('--durations',type=float,nargs='+',default=[0.,.1,.3,.6,1.,1.5,2.5])
    p.add_argument('--end',type=float,default=15.)
    p.add_argument('--fault-on',type=float,default=1.)
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--validate-only',action='store_true')
    p.add_argument('--cuda-graph',action='store_true')
    args=p.parse_args()
    if (not args.durations or args.durations[0]!=0 or any(b<=a for a,b in zip(args.durations,args.durations[1:]))
            or min(args.buses)<1 or max(args.buses)>118 or args.fault_on+max(args.durations)>=args.end):
        p.error('Require buses1..118, increasing durations starting at0, and clearing before observation end')
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(11)
    models=load_models(1 if args.validate_only else 54)
    validation=validate_batch(models)
    print('Batched planner validation',validation,flush=True)
    (args.output/'planner_validation.json').write_text(json.dumps(validation,indent=2))
    if args.validate_only:
        return
    planner=BatchPlanner(models,len(args.durations))
    if args.cuda_graph:
        sample=(torch.randn(54,1,8,device='cuda')*.01).expand(54,len(args.durations),8).clone()
        torch.manual_seed(902)
        expected=planner.act(sample,t0=True).clone()
        torch.testing.assert_close(expected,expected[:, :1].expand_as(expected),atol=2e-4,rtol=2e-4)
        planner.enable_cuda_graph()
        torch.manual_seed(902)
        actual=planner.act(sample,t0=True).clone()
        validation['cuda_graph_action']=float((actual-expected).abs().max())
        torch.testing.assert_close(actual,expected,atol=2e-4,rtol=2e-4)
        (args.output/'planner_validation.json').write_text(json.dumps(validation,indent=2))
    hashes={f'agent{i:02}.pt':hashlib.sha256((CHECKPOINT/f'agent{i:02}.pt').read_bytes()).hexdigest() for i in range(54)}
    protocol=dict(buses=args.buses,durations=args.durations,end_s=args.end,fault_on_s=args.fault_on,
        checkpoint=str(CHECKPOINT),sha256=hashes,seed=args.seed,integration_s=.001,decision_s=.01,
        fault='three_phase_ground_fault; 0.001ohm phase + 0.01ohm ground; current-zero opening; lines retained',
        failure='range of unwrapped angle displacements >= 2*pi, checked at electrical integration steps',
        control='54 frozen independent TD-MPC2 models, same original MPPI; independent batch dimensions',
        sampling='common random numbers across fault durations, independent across devices; seed reset per bus',
        observation='8 local features; elapsed/remaining fractions normalized to evaluation end_s',
        scope='existing one-update checkpoint; no further training',
        affected_source_definition='any sampled angle displacement relative to source median >= pi; diagnostic only')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    all_records=[]
    for bus in args.buses:
        for method in ['fixed','tdmpc2']:
            path=args.output/f'bus{bus:03}'/f'{method}.json'
            records=json.loads(path.read_text()) if path.exists() else run_bus(bus,method,planner,args.durations,args)
            all_records.extend(records)
            (args.output/'results.json').write_text(json.dumps(all_records,indent=2))
            print(f'Completed bus{bus} {method}: '+''.join('S' if r['survived'] else 'F' for r in records),flush=True)
    from vsg_bench.frontier import frontier_summary
    summary=[]
    for bus in args.buses:
        for method in ['fixed','tdmpc2']:
            records=[r for r in all_records if r['bus']==bus and r['method']==method]
            summary.append(dict(bus=bus,method=method,**frontier_summary(args.durations,[r['survived'] for r in records])))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    with (args.output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    assert hashes=={f'agent{i:02}.pt':hashlib.sha256((CHECKPOINT/f'agent{i:02}.pt').read_bytes()).hexdigest() for i in range(54)}


if __name__=='__main__':
    main()
