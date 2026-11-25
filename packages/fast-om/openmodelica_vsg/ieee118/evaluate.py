"""Freeze policy execution and retain both survival and recovery evidence."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import torch

from .mappo import MAPPOPolicy
from .env import FaultConfig, FaultEnv, recovered, recovery_metrics
from .network import ROOT, dump
from .plant import FaultPlant


def evaluate(policy, folder: Path, durations, h=.001, fault_buses=(69,), config=None, label='policy', fixed=None):
    config = config or FaultConfig(horizon_s=30., survival_only=False)
    durations = list(map(float, durations)); folder.mkdir(parents=True, exist_ok=True)
    plant = FaultPlant(len(durations), h=h, fault_buses=tuple(fault_buses)); env = FaultEnv(plant, config)
    obs, state = env.reset(durations=durations)
    active = np.ones(env.n, bool); rows = [[] for _ in durations]; ends = [None]*env.n
    start = time.perf_counter()
    for _ in range(env.horizon):
        if fixed is not None: actions = np.broadcast_to(fixed, (env.n, plant.ng, 2))
        elif policy is None: actions = np.zeros((env.n, plant.ng, 2))
        else: actions = policy.act(torch.from_numpy(obs), torch.from_numpy(state), True)[0].numpy()
        obs, state, reward, terminated, truncated, info = env.step(actions)
        if info['invalid_transition'].any(): raise FloatingPointError('Invalid evaluation excluded from physical results')
        for i in np.flatnonzero(active):
            rows[i].append({k:env.state[k][i].copy() for k in ('frequency','theta','power','time')} | dict(M=env.M[i].copy(), D=env.D[i].copy()))
        for episode in info['episodes']:
            i = episode['slot']
            if active[i]: ends[i] = episode; active[i] = False
        if not active.any(): break
        ids = np.flatnonzero(terminated)
        if len(ids): obs, state = env.reset(ids, durations=np.asarray(durations)[ids])
    outcomes = []
    for duration, records, end in zip(durations, rows, ends):
        if end is None: raise RuntimeError('Evaluation did not complete the requested horizon')
        arrays = {key:np.array([r[key] for r in records]) for key in records[0]}
        metrics = recovery_metrics(arrays['frequency'][-env.width:], arrays['theta'][-env.width:])
        survival = end['slip_s'] is None and abs(end['end_s']-config.horizon_s) < 1e-6
        recovery = survival and recovered(metrics, config) and (duration == 0 or all(v >= 0 for v in end['actual_open_s']))
        np.savez_compressed(folder/f'{label}_duration{duration:.4f}.npz', **arrays)
        outcomes.append(end | dict(survived=bool(survival), recovered=bool(recovery), recovery_metrics=metrics,
                                  max_frequency_spread_hz=float(np.ptp(arrays['frequency'], axis=1).max())))
    result = dict(label=label, h_s=h, fault_buses=list(fault_buses), environment=asdict(config), scenarios=outcomes, wall_s=time.perf_counter()-start)
    dump(folder/f'{label}.json', result)
    print({'evaluation':label, 'h':h, 'results':[(s['duration_s'], s['reason'], s['recovered']) for s in outcomes]}, flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--durations', nargs='+', type=float, default=[0., .5, 1., 1.5, 2., 2.5, 3., 3.1])
    parser.add_argument('--fault-buses', type=int, nargs='+', default=[69]); parser.add_argument('--h', type=float, default=.001)
    parser.add_argument('--label', default='baseline'); parser.add_argument('--output', type=Path, default=ROOT/'results/baseline_coarse')
    parser.add_argument('--fixed-high-d', action='store_true')
    args = parser.parse_args(); policy = None; config = None
    torch.set_num_threads(1)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        policy = MAPPOPolicy(checkpoint['obs_dim'], checkpoint['state_dim'], checkpoint['n_agents'])
        policy.load_state_dict(checkpoint['policy']); policy.eval(); config = FaultConfig(**checkpoint['environment'])
        if checkpoint['fault_buses'] != args.fault_buses: raise ValueError('Checkpoint fault configuration differs')
    if args.fixed_high_d and args.checkpoint: raise ValueError('Fixed comparator and learned checkpoint are exclusive')
    fixed = np.column_stack([np.zeros(54), np.ones(54)]) if args.fixed_high_d else None
    evaluate(policy, args.output, args.durations, args.h, args.fault_buses, config, args.label, fixed)
