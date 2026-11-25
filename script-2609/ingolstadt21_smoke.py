"""Ingolstadt21 原始配时运行诊断；不训练、不加载强化学习策略。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, cast

import matplotlib
import numpy as np
import sumolib
import traci
import traci.constants as tc

from output_paths import dated_output

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NETWORK = ROOT / 'packages/SUMO/sumo_rl/nets/RESCO/ingolstadt21'


def mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def plot(rows: list[dict[str, Any]], signals: list[dict[str, Any]], output: Path) -> None:
    if not rows:
        return
    minutes = [(r['time_s'] - rows[0]['time_s']) / 60 for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, layout='constrained')
    for field, label in [('running', 'On road'), ('pending', 'Pending insertion')]:
        axes[0].plot(minutes, [r[field] for r in rows], label=label)
    for field, label in [('network_halting', 'All non-internal lanes'),
                         ('controlled_halting', 'Controlled incoming lanes')]:
        axes[1].plot(minutes, [r[field] for r in rows], label=label)
    axes[2].plot(minutes, [r['arrived_total'] for r in rows], label='Completed trips')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Vehicles')
    axes[1].set_ylabel('Halting vehicles (<0.1 m/s)')
    axes[2].set_ylabel('Cumulative arrivals')
    axes[2].set_xlabel('Minutes since first sample')
    fig.suptitle('Ingolstadt21 | original signal programs | no RL | teleport disabled')
    fig.savefig(output / 'traffic_overview.png', dpi=160)
    plt.close(fig)
    ranked = sorted(signals, key=lambda r: r['mean_halting'], reverse=True)
    fig, ax = plt.subplots(figsize=(12, 8), layout='constrained')
    ax.barh([str(r['signal_id']) for r in ranked][::-1],
            [r['mean_halting'] for r in ranked][::-1])
    ax.set_xlabel('Mean halting vehicles on controlled incoming lanes')
    ax.set_title('Per-controller queues (shared lanes may occur in more than one controller)')
    fig.savefig(output / 'signal_queues.png', dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--seconds', type=int, default=3600,
                        help='原需求窗口内的运行秒数，最多3600；默认完整16:00–17:00')
    parser.add_argument('--sample-every', type=int, default=10)
    parser.add_argument('--timeout', type=int, default=1800, help='墙钟运行上限（秒）')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gui', action='store_true', help='需要可用的图形显示与sumo-gui')
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600 or min(args.sample_every, args.timeout) <= 0:
        parser.error('seconds须为1–3600，sample-every和timeout须为正数')
    config = NETWORK / 'ingolstadt21.sumocfg'
    begin_element = ET.parse(config).getroot().find('time/begin')
    if begin_element is None:
        raise ValueError('场景缺少起始时间')
    begin = float(begin_element.attrib['value'])
    binary = sumolib.checkBinary('sumo-gui' if args.gui else 'sumo')
    output = (args.output or dated_output(f'ingolstadt21_smoke_seed{args.seed}')).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    command = [binary, '-c', str(config), '--seed', str(args.seed),
               '--begin', str(begin), '--end', str(begin + args.seconds),
               '--step-length', '1', '--time-to-teleport', '-1', '--no-step-log', 'true',
               '--duration-log.statistics', 'true', '--summary-output', str(output / 'summary.xml'),
               '--tripinfo-output', str(output / 'tripinfo.xml'),
               '--tripinfo-output.write-unfinished', 'true',
               '--error-log', str(output / 'sumo_warnings.log')]
    if args.gui:
        command += ['--start', '--quit-on-end']
    report: dict[str, Any] = {
        'status': 'running', 'training_performed': False, 'seed': args.seed,
        'policy': 'original_network_signal_programs', 'teleport_disabled': True,
        'command': command, 'requested_seconds': args.seconds, 'begin_s': begin,
        'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in NETWORK.iterdir() if p.suffix in {'.xml', '.sumocfg'}},
        'metric_scope': 'network excludes internal lanes; controlled lanes are deduplicated',
        'sample_every_s': args.sample_every,
    }
    (output / 'report.json').write_text(json.dumps(report, indent=2))
    started = time.monotonic()
    connection: Any = None
    rows: list[dict[str, Any]] = []
    totals = dict(arrived_total=0, departed_total=0, collision_events=0, teleport_events=0)
    per_signal: dict[str, list[int]] = {}
    try:
        with (output / 'sumo_stdout.log').open('w') as log:
            cast(Any, traci).start(command, label='ingolstadt21_smoke', stdout=log)
        connection = cast(Any, traci).getConnection('ingolstadt21_smoke')
        report['sumo_version'] = connection.getVersion()
        ids = sorted(connection.trafficlight.getIDList())
        if len(ids) != 21:
            raise ValueError(f'Expected 21 controllers, got {len(ids)}')
        incoming = {identity: set(connection.trafficlight.getControlledLanes(identity)) for identity in ids}
        all_lanes = [lane for lane in connection.lane.getIDList() if not lane.startswith(':')]
        controlled = set().union(*incoming.values()) & set(all_lanes)
        per_signal = {identity: [] for identity in ids}
        states: dict[str, set[str]] = {identity: set() for identity in ids}
        report['controllers'] = {identity: sorted(lanes) for identity, lanes in incoming.items()}
        for lane in all_lanes:
            connection.lane.subscribe(lane, [tc.LAST_STEP_VEHICLE_HALTING_NUMBER])
        with (output / 'traffic.csv').open('w', newline='') as stream:
            writer = None
            for elapsed in range(1, args.seconds + 1):
                if time.monotonic() - started > args.timeout:
                    raise TimeoutError('Wall time limit exceeded; partial evidence retained')
                connection.simulationStep()
                totals['arrived_total'] += connection.simulation.getArrivedNumber()
                totals['departed_total'] += connection.simulation.getDepartedNumber()
                totals['collision_events'] += connection.simulation.getCollidingVehiclesNumber()
                totals['teleport_events'] += connection.simulation.getStartingTeleportNumber()
                for identity in ids:
                    states[identity].add(connection.trafficlight.getRedYellowGreenState(identity))
                if elapsed % args.sample_every and elapsed != args.seconds:
                    continue
                values = connection.lane.getAllSubscriptionResults()
                halting = {lane: int(values[lane][tc.LAST_STEP_VEHICLE_HALTING_NUMBER]) for lane in all_lanes}
                row = dict(time_s=connection.simulation.getTime(),
                           running=connection.vehicle.getIDCount(),
                           pending=len(connection.simulation.getPendingVehicles()),
                           network_halting=sum(halting.values()),
                           controlled_halting=sum(halting[lane] for lane in controlled), **totals)
                rows.append(row)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                for identity in ids:
                    per_signal[identity].append(sum(halting.get(lane, 0) for lane in incoming[identity]))
                if elapsed % 300 == 0 or elapsed == args.seconds:
                    print(f'{elapsed}/{args.seconds}s | on-road={row["running"]} '
                          f'pending={row["pending"]} halted={row["network_halting"]} '
                          f'arrived={row["arrived_total"]}', flush=True)
        report.update(status='completed', last_sample=rows[-1],
                      signal_state_counts={k: len(v) for k, v in states.items()})
    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        try:
            if connection is not None:
                connection.close()
        finally:
            signal_rows = [dict(signal_id=identity, mean_halting=mean(values),
                                max_halting=max(values)) for identity, values in per_signal.items() if values]
            if signal_rows:
                with (output / 'signal_queues.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(signal_rows[0]))
                    writer.writeheader()
                    writer.writerows(signal_rows)
            report.update(wall_seconds=time.monotonic() - started, **totals)
            report['mean_sampled_network_halting'] = mean([r['network_halting'] for r in rows])
            report['max_sampled_network_halting'] = max((r['network_halting'] for r in rows), default=None)
            trips_path = output / 'tripinfo.xml'
            try:
                trips = ET.parse(trips_path).getroot().findall('tripinfo')
                completed = [t for t in trips if float(t.attrib['arrival']) >= 0]
                report.update(completed_trips=len(completed), unfinished_inserted_trips=len(trips)-len(completed),
                              completed_trip_mean_duration_s=mean([float(t.attrib['duration']) for t in completed]),
                              completed_trip_mean_time_loss_s=mean([float(t.attrib['timeLoss']) for t in completed]))
            except (FileNotFoundError, ET.ParseError) as error:
                report['tripinfo_parse_error'] = str(error)
            (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
            plot(rows, signal_rows, output)
    print(f'完成，结果：{output}', flush=True)


if __name__ == '__main__':
    main()
