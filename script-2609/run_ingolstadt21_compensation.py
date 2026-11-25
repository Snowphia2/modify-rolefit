"""冻结IPPO和物理模型的在线API补偿试验，默认四组15分钟。"""

import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
from pathlib import Path

from evaluate_ingolstadt21_frozen import episode
from output_paths import dated_output
from mmarl_custom.envs.sumo.compensation import CompensationSettings
from mmarl_custom.world_models.traffic_compensation import CompensationConfig
from mmarl_custom.learning.frozen_policy import PolicySpec
from mmarl.framework.core.runtime.plugins.core.snapshot.sources import capture_sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes', nargs='+', choices=['ippo', 'persistence', 'fim-ode', 'odeformer'],
                        default=['ippo', 'persistence', 'fim-ode', 'odeformer'])
    parser.add_argument('--seed', type=int, default=9001)
    parser.add_argument('--seconds', type=int, default=900)
    parser.add_argument('--delay', type=int, default=60, help='遥测延迟秒数，默认60秒')
    parser.add_argument('--refresh', type=int, default=60)
    parser.add_argument('--min-unserved', type=int, default=90)
    parser.add_argument('--threshold', type=float, default=8)
    parser.add_argument('--api-url', default='http://127.0.0.1:8012')
    parser.add_argument('--checkpoint', type=Path, help='可选IPPO模型目录，需有actor_agent0–20.pt及训练config.json')
    parser.add_argument('--output', type=Path, default=dated_output('ingolstadt21_api_compensation_pilot'))
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600 or args.seconds % 10 or min(args.delay, args.refresh, args.min_unserved, args.threshold) <= 0:
        parser.error('seconds为10的倍数且不超过3600，其他时长与阈值为正数')
    policy_spec = None
    if args.checkpoint is not None:
        try:
            policy_spec = PolicySpec.from_checkpoint(args.checkpoint)
            config = policy_spec.config()
            if config['algo_args']['algo']['share_param'] or config['env_args'].get('state_type') != 'FP':
                raise ValueError('此补偿入口只接收独立IPPO权重')
        except (ValueError, KeyError) as error:
            parser.error(str(error))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_text(json.dumps(vars(args), default=str, indent=2))
    capture_sources(output / 'entrypoint_snapshot', (), (Path(__file__),))
    results = []
    for mode in args.modes:
        folder = output / f'{mode}_seed{args.seed}'
        folder.mkdir()
        settings = CompensationSettings(
            controller=CompensationConfig(mode=mode, refresh_s=args.refresh,
                                          min_unserved_s=args.min_unserved, backlog_threshold=args.threshold),
            delay_s=args.delay, api_url=args.api_url,
        )
        print(f'Start {mode}: frozen IPPO, {args.seconds}s, telemetry delay {args.delay}s', flush=True)
        with (folder / 'python.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
            result = episode('ippo_latest', args.seed, folder, args.seconds, compensation=settings, policy_spec=policy_spec)
        results.append(result)
        (output / 'results.json').write_text(json.dumps(results, indent=2))
        summary = result['compensation']
        print(f'{mode}: queue={result["controlled_queue_mean"]:.2f}, completed={result["completed"]}, '
              f'pending={result["end_pending"]}, overrides={summary["overrides"]}, '
              f'API ok/failed={summary["successful_api_calls"]}/{summary["failed_api_calls"]}', flush=True)
    print(output)


if __name__ == '__main__':
    main()
