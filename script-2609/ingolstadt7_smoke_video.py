"""检查 Ingolstadt7 原生仿真并录制原始信号配时视频，不训练策略。

uv run python script-2609/ingolstadt7_smoke_video.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from output_paths import dated_output
from typing import Any, cast

import imageio.v2 as imageio
import numpy as np
import sumolib
import traci
from PIL import Image, ImageDraw
from pyvirtualdisplay import Display


NETWORK = Path('packages/SUMO/sumo_rl/nets/RESCO/ingolstadt7')
SCENARIO: str = 'ingolstadt7'
BEGIN = 57600


def geometry() -> tuple[list[tuple[float, float]], list[dict[str, Any]]]:
    root = ET.parse(NETWORK / f'{SCENARIO}.net.xml').getroot()
    edges = {e.attrib['id']: e for e in root.findall('edge')}
    junctions = {j.attrib['id']: j for j in root.findall('junction')}
    signals = []
    for logic in root.findall('tlLogic'):
        name = logic.attrib['id']
        links = [c for c in root.findall('connection') if c.get('tl') == name]
        junction_ids = {edges[c.attrib['from']].attrib['to'] for c in links}
        coords = [(float(junctions[j].attrib['x']), float(junctions[j].attrib['y'])) for j in junction_ids]
        x, y = np.mean(coords, axis=0)
        lanes = {f"{c.attrib['from']}_{c.attrib['fromLane']}" for c in links}
        phases = [p.attrib['state'] for p in logic.findall('phase')
                  if 'y' not in p.attrib['state'] and any(c in 'Gg' for c in p.attrib['state'])]
        signals.append({'id': name, 'x': float(x), 'y': float(y),
                        'incoming_lanes': len(lanes), 'actions': len(phases),
                        'rl_observation_dim': len(phases) + 1 + 2 * len(lanes)})
    return [(s['x'], s['y']) for s in signals], signals


def native_check(output: Path, seed: int) -> dict[str, Any]:
    command = [sumolib.checkBinary('sumo'), '-c', str(NETWORK / 'ingolstadt7.sumocfg'),
               '--seed', str(seed), '--no-step-log', 'true', '--time-to-teleport', '-1',
               '--duration-log.statistics', 'true', '--summary-output', str(output / 'summary.xml'),
               '--tripinfo-output', str(output / 'tripinfo.xml'),
               '--tripinfo-output.write-unfinished', 'true']
    started = time.perf_counter()
    with (output / 'native_stdout.log').open('w') as stdout, (output / 'native_stderr.log').open('w') as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr, check=False, timeout=180)
    report: dict[str, Any] = {'command': command, 'exit_code': result.returncode,
                              'wall_seconds': time.perf_counter() - started}
    if result.returncode == 0:
        summary = ET.parse(output / 'summary.xml').getroot().findall('step')
        report['last_step'] = summary[-1].attrib
        trips = ET.parse(output / 'tripinfo.xml').getroot().findall('tripinfo')
        completed = [t for t in trips if float(t.attrib['arrival']) >= 0]
        report['completed_trips'] = len(completed)
        report['unfinished_inserted_trips'] = len(trips) - len(completed)
        report['completed_trip_mean_duration'] = float(np.mean([float(t.attrib['duration']) for t in completed]))
        report['completed_trip_mean_time_loss'] = float(np.mean([float(t.attrib['timeLoss']) for t in completed]))
    return report


def read_capture(path: Path) -> Image.Image:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            with Image.open(path) as image:
                return image.convert('RGB').copy()
        except (FileNotFoundError, OSError):
            time.sleep(0.01)
    raise TimeoutError(f'GUI screenshot was not completed: {path}')


def validate_video(path: Path) -> dict[str, Any]:
    reader = imageio.get_reader(path)
    try:
        metadata = reader.get_meta_data()
        count = cast(Any, reader).count_frames()
        first, last = reader.get_data(0), reader.get_data(count - 1)
        return {'codec': metadata['codec'], 'fps': metadata['fps'], 'size': metadata['size'],
                'duration': metadata['duration'], 'decoded_frame_count': count,
                'first_last_mean_pixel_difference': float(np.abs(first.astype(float) - last).mean())}
    finally:
        reader.close()


def record_video(output: Path, seed: int, warmup: int, seconds: int, stride: int, fps: int,
                 detail_ids: tuple[str, str] | None = None) -> dict[str, Any]:
    coords, signals = geometry()
    selected = sorted(signals, key=lambda s: s['incoming_lanes'], reverse=True)[:2]
    if detail_ids is not None:
        by_id = {s['id']: s for s in signals}
        selected = [by_id[identity] for identity in detail_ids]
    paths = [output / f'capture_{i}.png' for i in range(3)]
    views = ['View #0', 'detail_a', 'detail_b']
    sizes = [(640, 960), (960, 480), (960, 480)]
    frames = 0
    maximum_running = 0
    phase_states: dict[str, set[str]] = {s['id']: set() for s in signals}
    command = [sumolib.checkBinary('sumo-gui'), '-c', str(NETWORK / f'{SCENARIO}.sumocfg'),
               '--seed', str(seed), '--start', '--quit-on-end', '--delay', '0',
               '--no-step-log', 'true', '--time-to-teleport', '-1', '--window-size', '1600,1000',
               '--end', str(BEGIN + warmup + seconds + 10)]
    with Display(visible=False, size=(1600, 1000)):
        with (output / 'gui_stdout.log').open('w') as stdout:
            cast(Any, traci).start(command, label=f'{SCENARIO}_video', stdout=stdout)
        connection = cast(Any, traci).getConnection(f'{SCENARIO}_video')
        try:
            connection.gui.setSchema(views[0], 'real world')
            xs, ys = zip(*coords, strict=True)
            connection.gui.setBoundary(views[0], min(xs) - 80, min(ys) - 80, max(xs) + 80, max(ys) + 80)
            for view, signal in zip(views[1:], selected, strict=True):
                connection.gui.addView(view, 'real world')
                # SUMO GUI 在图形线程中异步创建视窗。
                deadline = time.monotonic() + 10
                while view not in connection.gui.getIDList():
                    if time.monotonic() > deadline:
                        raise TimeoutError(f'GUI view was not created: {view}')
                    connection.simulationStep()
                    time.sleep(0.05)
                connection.gui.setBoundary(view, signal['x'] - 180, signal['y'] - 90,
                                            signal['x'] + 180, signal['y'] + 90)
            connection.simulationStep(float(BEGIN + warmup))
            with imageio.get_writer(output / f'{SCENARIO}_fixed_time.mp4', fps=fps, codec='libx264',
                                    quality=8, macro_block_size=16, ffmpeg_log_level='error') as writer:
                for elapsed in range(seconds):
                    capture = elapsed % stride == 0
                    if capture:
                        for view, path, size in zip(views, paths, sizes, strict=True):
                            path.unlink(missing_ok=True)
                            connection.gui.screenshot(view, str(path.resolve()), *size)
                    connection.simulationStep()
                    maximum_running = max(maximum_running, connection.simulation.getMinExpectedNumber())
                    for signal in signals:
                        phase_states[signal['id']].add(connection.trafficlight.getRedYellowGreenState(signal['id']))
                    if not capture:
                        continue
                    images = [read_capture(path).resize(size) for path, size in zip(paths, sizes, strict=True)]
                    canvas = Image.new('RGB', (1600, 960), 'white')
                    canvas.paste(images[0], (0, 0))
                    canvas.paste(images[1], (640, 0))
                    canvas.paste(images[2], (640, 480))
                    draw = ImageDraw.Draw(canvas)
                    labels = [(0, 0, 640, f'{SCENARIO} | original signal timing | NOT an RL policy'),
                              (640, 0, 960, f"Junction detail A | {selected[0]['id'][:75]}"),
                              (640, 480, 960, f"Junction detail B | {selected[1]['id'][:75]}")]
                    for x, y, width, text in labels:
                        draw.rectangle((x, y, x + width, y + 36), fill='#132536')
                        draw.text((x + 8, y + 10), text, fill='white')
                    now = int(connection.simulation.getTime())
                    draw.rectangle((0, 922, 1600, 960), fill='#132536')
                    draw.text((12, 934), f"Simulation {now // 3600:02}:{now % 3600 // 60:02}:{now % 60:02} | "
                              f"vehicles on road: {connection.vehicle.getIDCount()} | playback: {stride * fps}x", fill='white')
                    cast(Any, writer).append_data(np.asarray(canvas))
                    if frames == 150:
                        canvas.save(output / 'preview.png')
                    frames += 1
                    if frames % 100 == 0:
                        print(f'Video frames: {frames}', flush=True)
        finally:
            connection.close()
    for path in paths:
        path.unlink(missing_ok=True)
    return {'path': str(output / f'{SCENARIO}_fixed_time.mp4'), 'frames': frames, 'fps': fps,
            'video_seconds': frames / fps, 'warmup_seconds': warmup, 'simulated_seconds': seconds,
            'playback_speed': stride * fps, 'selected_details': [s['id'] for s in selected],
            'maximum_expected_vehicles': maximum_running,
            'distinct_signal_states': {k: len(v) for k, v in phase_states.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=dated_output('ingolstadt7_smoke'))
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--warmup', type=int, default=300)
    parser.add_argument('--clip-seconds', type=int, default=900)
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--resume-video', action='store_true', help='复用已完成的原生仿真检查，仅重试录制')
    args = parser.parse_args()
    if min(args.clip_seconds, args.stride, args.fps) <= 0 or args.warmup < 0:
        parser.error('Clip duration, stride and fps must be positive; warmup must be nonnegative')
    if args.warmup + args.clip_seconds > 3600:
        parser.error('Video must remain within the original demand window')
    args.output.mkdir(parents=True, exist_ok=args.resume_video)
    _, signals = geometry()
    report: dict[str, Any] = {'policy': 'original_network_fixed_time_program', 'training_performed': False,
                              'seed': args.seed, 'signals': signals,
                              'hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in NETWORK.iterdir() if p.suffix == '.xml'}}
    (args.output / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    if args.resume_video:
        previous = json.loads((args.output / 'report.json').read_text())
        if previous['seed'] != args.seed or previous['hashes'] != report['hashes']:
            raise ValueError('Seed or original input hashes differ from the completed native check')
        report['native_simulation'] = previous['native_simulation']
    else:
        report['native_simulation'] = native_check(args.output, args.seed)
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if report['native_simulation']['exit_code'] != 0:
        raise RuntimeError('Original SUMO scenario failed; see native_stderr.log')
    report['video'] = record_video(args.output, args.seed, args.warmup, args.clip_seconds, args.stride, args.fps)
    report['video']['decoded_metadata'] = validate_video(args.output / 'ingolstadt7_fixed_time.mp4')
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
