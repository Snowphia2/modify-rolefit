"""A single independently budgeted IEEE118 uniform-duration MAPPO stage."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .mappo import MAPPOPolicy, MAPPORollout, PPOConfig
from openmodelica_vsg.ieee118.env import FaultConfig
from .runtime import evaluate, make_env, fingerprints, LAB
from openmodelica_vsg.ieee118.network import dump


def duration_grid(low, high, step=.01):
    count = round((high-low)/step)
    if low < 0 or high < low or step <= 0 or abs(low+count*step-high) > 1e-9: raise ValueError('Unaligned duration grid')
    return [round(low+j*step, 6) for j in range(count+1)]


def sample_durations(rng, bounds, count):
    ticks = np.rint(np.asarray(bounds)*10000).astype(int)
    if bounds[0] < 0 or bounds[1] <= bounds[0] or not np.allclose(ticks/10000, bounds, rtol=0, atol=1e-10):
        raise ValueError('Uniform bounds must align to the 100us clock')
    return rng.integers(ticks[0], ticks[1]+1, size=count)/10000.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True); parser.add_argument('--threads', type=int, default=24)
    parser.add_argument('--duration-range', type=float, nargs=2, required=True); parser.add_argument('--retention', type=float, nargs='*', default=[])
    parser.add_argument('--eval-durations', type=float, nargs='+', help='Explicit evaluation scenarios replacing the default grid')
    parser.add_argument('--total-steps', type=int, default=600000); parser.add_argument('--num-envs', type=int, default=24)
    parser.add_argument('--rollout-steps', type=int, default=512); parser.add_argument('--evaluation-every', type=int, default=4)
    parser.add_argument('--num-minibatches', type=int, choices=[1], help='One complete rollout batch per PPO epoch')
    parser.add_argument('--stage-min-steps', type=int, default=98304); parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--resume', type=Path); parser.add_argument('--survival-only', action='store_true')
    args = parser.parse_args()
    if args.survival_only: raise ValueError('These experiments use the original IEEE118 recovery task')
    alignment = json.loads((LAB/'reports/long_alignment_all.json').read_text())
    if not all(any(r['task']=='VSG118Fault-v0' and r['h']==h and all(r['finished']) for r in alignment) for h in (.001,.0001)):
        raise RuntimeError('Missing long-trajectory alignment evidence')
    if args.total_steps <= 0 or args.num_envs < 1 or args.total_steps % args.num_envs or args.rollout_steps <= 0 or args.evaluation_every <= 0:
        raise ValueError('Invalid sampling budget')
    if (args.output/'manifest.json').exists(): raise FileExistsError('Training output already contains a manifest')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    fault_buses = (69,); config = FaultConfig(horizon_s=30., survival_only=args.survival_only)
    env = make_env(args.num_envs,args.threads); plant = env.plant
    obs, state = env.reset(durations=sample_durations(rng, args.duration_range, env.n))
    policy = MAPPOPolicy(env.obs_dim, env.state_dim, env.ng)
    with torch.no_grad():
        policy.actor[-1].weight.zero_(); policy.actor[-1].bias.zero_(); policy.log_std.fill_(-2.)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4, eps=1e-5)
    previous_steps = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
        if checkpoint['environment'] != asdict(config) or checkpoint['fault_buses'] != list(fault_buses): raise ValueError('Resume scenario differs')
        if checkpoint['source_hashes'] != fingerprints(): raise ValueError('Resume source fingerprint differs')
        policy.load_state_dict(checkpoint['policy']); optimizer.load_state_dict(checkpoint['optimizer'])
        previous_steps = checkpoint['cumulative_joint_steps']
    ppo = PPOConfig(gamma=config.gamma, gae_lambda=.995, epochs=4,
                    minibatch_size=args.rollout_steps*args.num_envs if args.num_minibatches == 1 else 512,
                    entropy_coef=.001, target_kl=.03)
    if args.eval_durations is not None and (not np.isfinite(args.eval_durations).all() or any(v < 0 for v in args.eval_durations)):
        raise ValueError('Explicit evaluation durations must be finite and nonnegative')
    eval_durations = sorted(set(args.eval_durations)) if args.eval_durations is not None else sorted(set([0.]+args.retention+duration_grid(*args.duration_range)))
    manifest = dict(status='running', environment=asdict(config), ppo=asdict(ppo), source_hashes=fingerprints(),
                    fault_buses=list(fault_buses), duration_range=args.duration_range, evaluation_durations=eval_durations,
                    n_agents=env.ng, obs_dim=env.obs_dim, state_dim=env.state_dim, requested_steps=args.total_steps,
                    seed=args.seed, previous_joint_steps=previous_steps,
                    num_minibatches=args.num_minibatches,backend='VSG118Fault-v0 EnvPool C++',num_envs=args.num_envs,rollout_steps=args.rollout_steps,threads=args.threads,initial_log_std=-2.,
                    resume_sha256=hashlib.sha256(args.resume.read_bytes()).hexdigest() if args.resume else None,
                    started_epoch=time.time())
    dump(args.output/'manifest.json', manifest)
    count = updates = episodes = pass_streak = 0; start = time.perf_counter()
    keys = ('observations','states','raw_actions','logprobs','values','rewards','next_values','terminated','truncated')
    try:
        with (args.output/'training.jsonl').open('w', buffering=1) as log, (args.output/'episodes.jsonl').open('w', buffering=1) as ep_log:
            while count < args.total_steps:
                buffers = {key:[] for key in keys}; length = min(args.rollout_steps, (args.total_steps-count)//env.n)
                for _ in range(length):
                    ot, st = torch.from_numpy(obs), torch.from_numpy(state)
                    actions, raw, lp, values = policy.act(ot, st)
                    for key, value in zip(keys[:5], (ot, st, raw, lp, values)): buffers[key].append(value)
                    obs, state, rewards, term, trunc, info = env.step(actions.numpy())
                    if info['invalid_transition'].any():
                        np.savez_compressed(args.output/'invalid_state.npz', x=plant.x, theta=plant.theta, omega=plant.delta_omega)
                        raise FloatingPointError('Invalid numerical transition excluded from PPO')
                    for key, value in zip(keys[5:], (torch.from_numpy(rewards), policy.value(torch.from_numpy(state)), torch.from_numpy(term), torch.from_numpy(trunc))):
                        buffers[key].append(value)
                    count += env.n
                    for episode in info['episodes']:
                        episodes += 1; ep_log.write(json.dumps(dict(joint_steps=count, **episode))+'\n')
                    ids = np.flatnonzero(term)
                    if len(ids): obs, state = env.reset(ids, durations=sample_durations(rng, args.duration_range, len(ids)))
                rollout = MAPPORollout(**{key:torch.stack(value) for key, value in buffers.items()})
                update_config = replace(ppo, minibatch_size=length*env.n) if args.num_minibatches == 1 else ppo
                stats = policy.update(rollout, optimizer, update_config); updates += 1
                record = dict(joint_steps=count, agent_steps=count*env.ng, update=updates, episodes=episodes,
                              wall_s=time.perf_counter()-start, steps_per_s=count/(time.perf_counter()-start),
                              rollout_joint_steps=length*env.n, minibatch_size=update_config.minibatch_size,
                              minibatches_per_epoch=1 if args.num_minibatches == 1 else int(np.ceil(length*env.n/update_config.minibatch_size)), **stats)
                log.write(json.dumps(record)+'\n'); print(json.dumps(record), flush=True); dump(args.output/'progress.json', record)
                checkpoint = dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(), joint_steps=count,
                                  cumulative_joint_steps=previous_steps+count, obs_dim=env.obs_dim, state_dim=env.state_dim,
                                  n_agents=env.ng, environment=asdict(config), fault_buses=list(fault_buses),
                                  evaluation_durations=eval_durations, source_hashes=fingerprints())
                temporary = args.output/'checkpoint.tmp'; torch.save(checkpoint, temporary); temporary.replace(args.output/'checkpoint.pt')
                if updates % args.evaluation_every == 0:
                    result = evaluate(policy, args.output/'evaluation', eval_durations, threads=args.threads, label=f'step{count}')
                    pass_streak = pass_streak+1 if all(row['success'] for row in result['scenarios']) else 0
                    # Fixed requested budget is always completed in this comparison.
        result = evaluate(policy, args.output/'evaluation', eval_durations, threads=args.threads, label='final')
        manifest.update(status='completed', joint_steps=count, cumulative_joint_steps=previous_steps+count,
                        agent_steps=count*env.ng, episodes=episodes, wall_s=time.perf_counter()-start,
                        final_grid_pass=all(row['success'] for row in result['scenarios']), finished_epoch=time.time())
        dump(args.output/'manifest.json', manifest)
    except Exception as error:
        manifest.update(status='error', error=str(error), joint_steps=count); dump(args.output/'manifest.json', manifest); raise
    finally:
        env.close()


if __name__ == '__main__': main()
