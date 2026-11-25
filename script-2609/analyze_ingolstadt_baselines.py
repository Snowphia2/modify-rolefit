"""读取已有 MAPPO/IPPO 日志与轨迹，不创建环境、不训练。"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from output_paths import dated_output

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def series(data: dict, suffix: str) -> np.ndarray:
    matches = [np.asarray(v, dtype=float) for k, v in data.items() if k.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f'Expected one series for {suffix}, found {len(matches)}')
    return matches[0]


def analyze(label: str, result: Path, trajectories: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cfg = json.loads((result / 'config.json').read_text())
    logs = json.loads((result / 'logs/summary.json').read_text())
    progress = np.loadtxt(result / 'progress.txt', delimiter=',', ndmin=2)
    args = cfg['algo_args']
    steps = args['train']['episode_length']
    train_reward = series(logs, '/critic/average_step_rewards')
    wait = series(logs, '/eval_system_total_waiting_time_avg')
    wait_all = series(logs, '/eval_system_total_waiting_time_all')
    assert np.array_equal(wait[:, 1], progress[:, 0])
    assert np.array_equal(wait_all[:, 1], progress[:, 0])
    records = []
    for path in trajectories.glob('*.npz'):
        with np.load(path) as d:
            records.append({
                'path': path, 'seed': int(d['seed']),
                'queue': d['queued'][1:].copy(), 'agents': d['agents'].copy(),
                'n_steps': len(d['actions']),
            })
    # 当前环境工厂的评估种子为训练 seed * 50000 + rank * 10000，reset 后递增。
    boundary = args['seed']['seed'] * 50000
    evaluations = sorted([r for r in records if r['seed'] >= boundary], key=lambda r: r['seed'])
    assert len(evaluations) == len(progress)
    rows = []
    for index, record in enumerate(evaluations):
        q = record['queue']
        assert record['n_steps'] == steps
        # CTDE 共享平均奖励 * 7，与 DTDE 各自奖励求和，均为 -全网排队数。
        np.testing.assert_allclose(-q.sum(), progress[index, 1], rtol=1e-6)
        rows.append({
            'algorithm': label, 'env_steps': int(progress[index, 0]),
            'eval_seed': record['seed'], 'episode_return': float(progress[index, 1]),
            'mean_queue_per_intersection': float(q.mean()),
            'mean_network_queue': float(q.sum(axis=1).mean()),
            'waiting_snapshot_sum_mean': float(wait[index, 2]),
            'waiting_snapshot_count': int(round(wait_all[index, 2] / wait[index, 2])),
        })
    eval_frame = pd.DataFrame(rows)
    last = evaluations[-1]
    nodes = pd.DataFrame({
        'algorithm': label, 'agent': [str(a) for a in last['agents']],
        'mean_queue': last['queue'].mean(axis=0),
    })
    training = pd.DataFrame({
        'algorithm': label, 'env_steps': train_reward[:, 1].astype(int),
        'mean_queue_per_intersection': -train_reward[:, 2],
    })
    actors = [torch.load(result / f'models/actor_agent{i}.pt', map_location='cpu', weights_only=True)
              for i in range(len(last['agents']))]
    equal = [all(torch.equal(v, actors[i][k]) for k, v in actors[0].items()) for i in range(len(actors))]
    critic = torch.load(result / 'models/critic_agent.pt', map_location='cpu', weights_only=True)
    best_index = int(eval_frame['mean_queue_per_intersection'].argmin())
    summary = {
        'result': str(result), 'trajectory_folder': str(trajectories),
        'budget': args['train']['num_env_steps'], 'train_seed': args['seed']['seed'],
        'train_updates': len(training), 'evaluation_checkpoints': len(rows),
        'training_episodes': len(records) - len(evaluations),
        'all_logged_values_finite': all(np.isfinite(np.asarray(v, dtype=float)).all() for v in logs.values()),
        'latest_weights_present': (result / 'models/latest/critic_agent.pt').exists(),
        'best_actor_identical_to_agent0': equal,
        'independent_critics_in_best_checkpoint': sum(k.endswith('v_out.weight') for k in critic),
        'final': rows[-1], 'best_logged_queue': rows[best_index],
        'last5_checkpoint_mean_queue': float(eval_frame['mean_queue_per_intersection'].tail(5).mean()),
        'final_train_mean_queue': float(training['mean_queue_per_intersection'].iloc[-1]),
        'first_to_last_log_minutes': float((train_reward[-1, 0] - train_reward[0, 0]) / 60),
    }
    return summary, eval_frame, nodes, training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ctde-result', type=Path, required=True)
    parser.add_argument('--ctde-trajectories', type=Path, required=True)
    parser.add_argument('--dtde-result', type=Path, required=True)
    parser.add_argument('--dtde-trajectories', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=dated_output('ingolstadt7_baseline_comparison'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summaries, evaluations, nodes, trains = {}, [], [], []
    for label, result, trajectory in [
        ('MAPPO / CTDE', args.ctde_result, args.ctde_trajectories),
        ('IPPO / DTDE', args.dtde_result, args.dtde_trajectories),
    ]:
        summary, evaluation, node, training = analyze(label, result, trajectory)
        summaries[label] = summary
        evaluations.append(evaluation)
        nodes.append(node)
        trains.append(training)
    assert evaluations[0]['eval_seed'].tolist() == evaluations[1]['eval_seed'].tolist()
    assert evaluations[0]['env_steps'].tolist() == evaluations[1]['env_steps'].tolist()
    a, b = summaries.values()
    comparisons = {
        'final_queue_reduction_percent': 100 * (1 - b['final']['mean_queue_per_intersection'] / a['final']['mean_queue_per_intersection']),
        'final_waiting_snapshot_metric_reduction_percent': 100 * (1 - b['final']['waiting_snapshot_sum_mean'] / a['final']['waiting_snapshot_sum_mean']),
        'last5_checkpoint_queue_reduction_percent': 100 * (1 - b['last5_checkpoint_mean_queue'] / a['last5_checkpoint_mean_queue']),
    }
    (args.output / 'summary.json').write_text(json.dumps(
        {'runs': summaries, 'comparison': comparisons}, indent=2, ensure_ascii=False,
    ))
    pd.concat(evaluations).to_csv(args.output / 'evaluation_metrics.csv', index=False)
    pd.concat(nodes).to_csv(args.output / 'final_nodes.csv', index=False)
    pd.concat(trains).to_csv(args.output / 'training_metrics.csv', index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for eval_frame, training, node in zip(evaluations, trains, nodes, strict=True):
        label = eval_frame['algorithm'].iloc[0]
        axes[0, 0].plot(eval_frame['env_steps'], eval_frame['mean_queue_per_intersection'], 'o-', label=label)
        axes[0, 1].plot(eval_frame['env_steps'], eval_frame['waiting_snapshot_sum_mean'], 'o-', label=label)
        axes[1, 0].plot(training['env_steps'], training['mean_queue_per_intersection'], label=label, alpha=0.8)
        offset = -0.18 if label.startswith('MAPPO') else 0.18
        axes[1, 1].bar(np.arange(len(node)) + offset, node['mean_queue'], width=0.36, label=label)
    titles = ['Evaluation queue (lower is better)', 'Evaluation waiting snapshot metric (lower is better)',
              'Training queue (stochastic policy)', 'Final evaluation queue by intersection (seed 550027)']
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.set_xlabel('Environment steps (all rollout workers)')
    axes[0, 0].set_ylabel('Vehicles / intersection')
    axes[0, 1].set_ylabel('Sum of current vehicle waiting times (s)')
    axes[1, 0].set_ylabel('Vehicles / intersection')
    axes[1, 1].set_ylabel('Vehicles / intersection')
    axes[1, 1].set_xticks(range(7), [f'Agent {i}' for i in range(7)])
    fig.suptitle('Ingolstadt7: one training seed, one episode per evaluation checkpoint', fontsize=12)
    fig.savefig(args.output / 'baseline_comparison.png', dpi=180)
    plt.close(fig)
    print(json.dumps({'output': str(args.output), 'comparison': comparisons,
                      'final': {k: v['final'] for k, v in summaries.items()}}, indent=2))


if __name__ == '__main__':
    main()
