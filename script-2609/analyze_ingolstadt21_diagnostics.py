"""分析两次只读IPPO重跑，定位源头积压和实际相位服务。"""

from collections import Counter
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs-2609/261029/ingolstadt21_ippo_congestion_diagnostics'
SOURCE = '10425609#0'
SIGNAL = 'gneJ143'


def main() -> None:
    trips = {t.attrib['id']: t.attrib for t in ET.parse(
        ROOT / 'packages/SUMO/sumo_rl/nets/RESCO/ingolstadt21/ingolstadt21.rou.xml').getroot().findall('trip')}
    planned = sum(t['from'] == SOURCE and float(t['depart']) < 61200 for t in trips.values())
    summary = {}
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
    for seed in (9001, 9003):
        folder = BASE / f'ippo_seed{seed}'
        with np.load(folder / 'trajectory.npz') as a, np.load(
            ROOT / f'outputs-2609/261029/ingolstadt21_frozen_evaluation/ippo_latest_seed{seed}/trajectory.npz') as b:
            equal = {key: bool(np.array_equal(a[key], b[key])) for key in ('actions', 'queued', 'times', 'agents')}
            assert all(equal.values())
            index = list(a['agents']).index(SIGNAL)
            local_queue = float(a['queued'][1:, index].mean())
        with (folder / 'pending_origins.csv').open() as stream:
            pending = [r for r in csv.DictReader(stream) if r['origin_edge'] == SOURCE]
        axes[0].plot([(float(r['time'])-57600)/60 for r in pending],
                     [int(r['pending']) for r in pending], label=f'seed {seed}',
                     linestyle='-' if seed == 9001 else '--')
        phases = Counter()
        with (folder / 'actual_phases.csv').open() as stream:
            for r in csv.DictReader(stream):
                if r['signal_id'] == SIGNAL:
                    phases[r['actual_green_phase']] += 1
        assert sum(phases.values()) == 3600 and phases['2'] == 0
        with (folder / 'movement_summary.csv').open() as stream:
            movements = [r for r in csv.DictReader(stream)
                         if r['signal_id'] == SIGNAL and r['incoming_lane'].startswith('10425609#1')]
        assert len(movements) == 3 and all(int(r['green_seconds']) == 0 for r in movements)
        with (folder / 'lane_snapshots.csv').open() as stream:
            short_edge = [r for r in csv.DictReader(stream) if r['edge'] == '10425609#1']
        assert len(short_edge) == 0  # Empty lanes are deliberately omitted by the recorder.
        source_trips = [t.attrib for t in ET.parse(folder / 'tripinfo.xml').getroot().findall('tripinfo')
                        if trips[t.attrib['id']]['from'] == SOURCE]
        fixed_file = ROOT / f'outputs-2609/261029/ingolstadt21_frozen_evaluation/fixed_seed{seed}/tripinfo.xml'
        fixed_trips = [t.attrib for t in ET.parse(fixed_file).getroot().findall('tripinfo')
                       if trips[t.attrib['id']]['from'] == SOURCE]
        final_pending = json.loads((folder / 'pending_final.json').read_text())
        data = dict(exact_reproduction=equal, planned_source_vehicles=planned,
                    ippo_source_inserted=len(source_trips),
                    ippo_source_completed=sum(float(t['arrival']) >= 0 for t in source_trips),
                    source_final_pending=len(final_pending[SOURCE]),
                    all_final_pending=sum(len(ids) for ids in final_pending.values()),
                    fixed_source_inserted=len(fixed_trips),
                    fixed_source_completed=sum(float(t['arrival']) >= 0 for t in fixed_trips),
                    actual_phase_seconds=dict(phases), movement_stats=movements,
                    short_edge_occupied_samples=len(short_edge), local_reward_queue_mean=local_queue,
                    first_pending_sample_s=float(pending[0]['time']),
                    max_depart_delay_s=max(float(r['max_depart_delay']) for r in pending),
                    max_inserted_source_waiting_s=max(float(t['waitingTime']) for t in source_trips),
                    sampled_source_pending_vehicle_seconds=sum(int(r['pending'])*10 for r in pending))
        assert len(source_trips) + len(final_pending[SOURCE]) == planned
        summary[str(seed)] = data
    phases = summary['9001']['actual_phase_seconds']
    axes[0].set(title='Pending vehicles at origin 10425609#0', xlabel='Minutes after 16:00', ylabel='Vehicles')
    axes[0].legend()
    axes[1].bar(['Phase 0', 'Phase 1', 'Phase 2', 'Yellow'], [phases.get(k, 0) for k in ('0', '1', '2', '-1')],
                color=['#719fbf', '#719fbf', '#d34f4f', '#deb765'])
    axes[1].set(title='gneJ143 actual service (same in both runs)', ylabel='Seconds in one-hour episode')
    labels = ['IPPO 9001', 'Fixed 9001', 'IPPO 9003', 'Fixed 9003']
    completed = [summary['9001']['ippo_source_completed'], summary['9001']['fixed_source_completed'],
                 summary['9003']['ippo_source_completed'], summary['9003']['fixed_source_completed']]
    axes[2].bar(labels, completed, color=['#d34f4f', '#719fbf']*2)
    axes[2].set(title='Completed trips from this origin (230 planned)', ylabel='Vehicles', ylim=(0, 240))
    axes[2].tick_params(axis='x', labelrotation=20)
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    fig.savefig(BASE / 'starvation_diagnosis.png', dpi=170)
    plt.close(fig)
    (BASE / 'starvation_diagnosis.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({seed: {k: v for k, v in data.items() if k != 'movement_stats'}
                      for seed, data in summary.items()}, indent=2))


if __name__ == '__main__':
    main()
