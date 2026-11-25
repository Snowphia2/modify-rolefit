"""汇总冻结评估的配对种子结果和曲线。"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs-2609/261029/ingolstadt21_frozen_evaluation'
METHODS = ['fixed', 'mappo_best', 'mappo_latest', 'ippo_latest']
METRICS = ['controlled_queue_mean', 'network_halting_mean', 'completed',
           'end_running', 'end_pending', 'completed_mean_duration_s', 'completed_mean_time_loss_s']


def main() -> None:
    results = json.loads((OUTPUT / 'results.json').read_text())
    assert len(results) == 12
    assert len({(r['method'], r['seed']) for r in results}) == 12
    assert all(r['decision_steps'] == 360 and r['training_performed'] is False for r in results)
    assert len({r['network_sha256'] for r in results}) == 1
    assert len({r['route_sha256'] for r in results}) == 1
    assert len({tuple(r['agents']) for r in results}) == 1
    for row in results:
        folder = OUTPUT / f'{row["method"]}_seed{row["seed"]}'
        with np.load(folder / 'trajectory.npz') as data:
            assert data['queued'].shape == (361, 21)
            assert np.isclose(data['queued'][1:].sum() / 360, row['controlled_queue_mean'])
            np.testing.assert_array_equal(np.diff(data['times']), 10)
    aggregate = {}
    for method in METHODS:
        records = [r for r in results if r['method'] == method]
        assert sorted(r['seed'] for r in records) == [9001, 9002, 9003]
        aggregate[method] = {metric: dict(mean=float(np.mean([r[metric] for r in records])),
                                         std=float(np.std([r[metric] for r in records], ddof=1)),
                                         minimum=min(r[metric] for r in records),
                                         maximum=max(r[metric] for r in records)) for metric in METRICS}
        aggregate[method]['collision_or_teleport_recorded'] = any(r['collisions'] or r['teleports'] for r in records)
    (OUTPUT / 'aggregate.json').write_text(json.dumps(aggregate, indent=2))
    with (OUTPUT / 'episode_metrics.csv').open('w', newline='') as stream:
        keys = ['method', 'seed', *METRICS, 'collisions', 'teleports', 'wall_seconds']
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(results)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    labels = ['Fixed', 'MAPPO best', 'MAPPO latest', 'IPPO latest']
    for ax, metric, title in zip(axes, METRICS[:3], ['Controlled incoming queue', 'Network halting', 'Completed trips'], strict=True):
        values = [aggregate[m][metric]['mean'] for m in METHODS]
        deviations = [aggregate[m][metric]['std'] for m in METHODS]
        ax.bar(labels, values, yerr=deviations, capsize=4, color=['#929ca7', '#4595ca', '#83bdd9', '#e49b38'])
        for i, method in enumerate(METHODS):
            ax.scatter([i] * 3, [r[metric] for r in results if r['method'] == method], color='#26333e', s=14, zorder=3)
        ax.set_title(title)
        ax.set_ylabel('Vehicles')
        ax.tick_params(axis='x', labelrotation=20)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Ingolstadt21 frozen evaluation | seeds 9001, 9002, 9003 | mean +/- sample SD')
    fig.savefig(OUTPUT / 'comparison.png', dpi=170)
    plt.close(fig)
    for method in METHODS:
        print(method, {metric: round(aggregate[method][metric]['mean'], 3) for metric in METRICS},
              'collision_or_teleport', aggregate[method]['collision_or_teleport_recorded'])


if __name__ == '__main__':
    main()
