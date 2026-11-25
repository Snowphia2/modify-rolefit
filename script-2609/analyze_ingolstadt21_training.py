"""只分析已有Ingolstadt21日志、轨迹和权重，不启动仿真或训练。"""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs-2609/261029/ingolstadt21_training_analysis'
RUNS = {
    'MAPPO': ROOT / 'outputs-2609/261028/ingolstadt21_mappo/261028/1846/56-721-sumo/train/result',
    'IPPO': ROOT / 'outputs-2609/261028/ingolstadt21_ippo_dtde/261028/1847/20-351-sumo/train/result',
}


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    summary = {}
    for method, run in RUNS.items():
        config = json.loads((run / 'config.json').read_text())
        raw = np.loadtxt(run / 'progress.txt', delimiter=',', ndmin=2)
        parent = ROOT / f'outputs-2609/261028/ingolstadt21_{"mappo" if method == "MAPPO" else "ippo_dtde"}'
        trajectories = list((parent / 'trajectories').glob('*/*.npz'))
        evaluation = []
        training_count = 0
        for path in trajectories:
            with np.load(path) as data:
                seed = int(data['seed'])
                queues = data['queued']
                assert queues.shape == (361, 21)
                assert np.isfinite(queues).all()
                assert data['times'][0] == 57600 and data['times'][-1] == 61200
                np.testing.assert_array_equal(np.diff(data['times']), 10)
                if seed >= 500000:
                    evaluation.append((seed, float(queues[1:].sum()), str(path)))
                else:
                    training_count += 1
        evaluation.sort()
        assert len(evaluation) == len(raw)
        for (seed, total, path), (step, reward) in zip(evaluation, raw, strict=True):
            assert np.isclose(total, -reward, atol=.01)
            records.append(dict(method=method, step=int(step), eval_seed=seed,
                                total_queue_mean=total / 360, per_agent_queue_mean=total / (360 * 21),
                                episode_reward=float(reward), trajectory=path))
        best = int(np.argmax(raw[:, 1]))
        summary[method] = dict(run=str(run), requested_steps=config['algo_args']['train']['num_env_steps'],
                               last_evaluation_step=int(raw[-1, 0]), best_evaluation_step=int(raw[best, 0]),
                               best_queue_mean=float(-raw[best, 1] / 360),
                               last_queue_mean=float(-raw[-1, 1] / 360),
                               training_trajectories=training_count, evaluation_trajectories=len(evaluation),
                               best_weight_files=len(list((run / 'models').glob('*.pt'))),
                               latest_weight_files=len(list((run / 'models/latest').glob('*.pt'))))
    with (OUTPUT / 'evaluation_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (OUTPUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    for method in RUNS:
        points = [r for r in records if r['method'] == method]
        ax.plot([r['step'] for r in points], [r['total_queue_mean'] for r in points],
                marker='o', label=method + (' (interrupted)' if method == 'MAPPO' else ''))
    ax.set(xlabel='Cumulative environment steps', ylabel='Mean total queue on controlled incoming lanes (vehicles)',
           title='Ingolstadt21 | 1 training seed | 1 evaluation episode per checkpoint')
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(OUTPUT / 'evaluation_queues.png', dpi=170)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
