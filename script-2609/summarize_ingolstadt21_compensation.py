"""汇总冻结模型在线API补偿的开发性试跑，不做模型优越性判定。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    results = json.loads((args.output / 'results.json').read_text())
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for result in results:
        summary = result['compensation']
        mode = summary['mode']
        assert result['training_performed'] is False
        folder = args.output / f'{mode}_seed{result["seed"]}'
        decisions = [json.loads(line) for line in (folder / 'compensation_decisions.jsonl').read_text().splitlines()]
        assert all(e.get('context_latest_time_s', -1) < e['time_s'] for e in decisions)
        for event in decisions:
            if 'api_request' in event:
                request = event['api_request']
                assert request['context_times'][-1] < request['future_times'][0]
        if mode in ('fim-ode', 'odeformer'):
            assert summary['successful_api_calls'] > 0 and summary['overrides_using_api_prediction'] > 0
        with (folder / 'traffic.csv').open() as stream:
            traffic = list(csv.DictReader(stream))
        minutes = [(float(r['time_s'])-57600)/60 for r in traffic]
        axes[0].plot(minutes, [int(r['pending']) for r in traffic], label=mode)
        axes[1].plot(minutes, [int(r['arrived']) for r in traffic], label=mode)
        rows.append(dict(mode=mode, seconds=result['seconds'], seed=result['seed'],
                         controlled_queue_mean=result['controlled_queue_mean'],
                         network_halting_mean=result['network_halting_mean'], completed=result['completed'],
                         pending=result['end_pending'], remaining=result['end_running'],
                         api_success=summary['successful_api_calls'], api_failure=summary['failed_api_calls'],
                         overrides=summary['overrides'], model_overrides=summary['overrides_using_api_prediction']))
    assert len({r['seconds'] for r in rows}) == 1 and len({r['seed'] for r in rows}) == 1
    for ax, title in zip(axes, ('Pending insertion', 'Completed trips'), strict=True):
        ax.set(title=title, xlabel='Minutes after 16:00', ylabel='Vehicles')
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle('J16 prediction-assisted correction | frozen IPPO | development pilot')
    fig.savefig(args.output / 'comparison.png', dpi=160)
    plt.close(fig)
    with (args.output / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    identity = args.output / 'physical_model_identity.json'
    if identity.exists():
        data = json.loads(identity.read_text())
        for weight in data['weights']:
            assert hashlib.sha256(Path(weight['path']).read_bytes()).hexdigest() == weight['sha256']
        data['weights_unchanged_after_pilot'] = True
        identity.write_text(json.dumps(data, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
