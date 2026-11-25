"""录制Ingolstadt21原始配时：全景与两个排队路口，不训练策略。"""

import argparse
import hashlib
import json
from pathlib import Path

import ingolstadt7_smoke_video as recorder
from output_paths import dated_output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=dated_output('ingolstadt21_video_seed11'))
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--warmup', type=int, default=1800)
    parser.add_argument('--clip-seconds', type=int, default=900)
    parser.add_argument('--stride', type=int, default=2)
    parser.add_argument('--fps', type=int, default=10)
    args = parser.parse_args()
    if min(args.clip_seconds, args.stride, args.fps) <= 0 or args.warmup < 0:
        parser.error('时长、stride、fps须为正数，warmup非负')
    if args.warmup + args.clip_seconds + 1 > 3600:
        parser.error('视频与截图推进须在原始一小时需求窗口内')
    root = Path(__file__).resolve().parents[1]
    recorder.NETWORK = root / 'packages/SUMO/sumo_rl/nets/RESCO/ingolstadt21'
    recorder.SCENARIO = 'ingolstadt21'
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    (args.output / 'recorder_source.py').write_bytes(Path(recorder.__file__).read_bytes())
    report = dict(policy='original_signal_programs_not_RL', seed=args.seed,
                  hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in recorder.NETWORK.iterdir() if p.suffix in {'.xml', '.sumocfg'}})
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    report['video'] = recorder.record_video(
        args.output, args.seed, args.warmup, args.clip_seconds, args.stride, args.fps,
        detail_ids=('243641585', 'gneJ207'),
    )
    report['decoded'] = recorder.validate_video(args.output / 'ingolstadt21_fixed_time.mp4')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
