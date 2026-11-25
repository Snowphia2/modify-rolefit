"""本地观测、本地奖励、每台VSG独立策略的IPPO训练入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .sampling import read_training_source
from .train import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scenario', type=Path)
    parser.add_argument('--steps', type=int, required=True, help='累计联合环境步，不乘VSG数量')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--rollout', type=int)
    parser.add_argument('--batch', type=int)
    parser.add_argument('--hidden', type=int, nargs='+')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--preserve-rollout', action='store_true')
    parser.add_argument('--electrical-backend', choices=['python', 'envpool'])
    parser.add_argument('--envpool-threads', type=int)
    parser.add_argument('--log-interval', type=int, default=1000, help='每多少联合步打印进度，0关闭')
    args = parser.parse_args()
    report = train(
        read_training_source(args.scenario), 'ippo_local', args.steps, args.output,
        seed=args.seed, rollout_steps=args.rollout, batch=args.batch,
        hidden=tuple(args.hidden) if args.hidden else None, resume=args.resume,
        preserve_rollout=args.preserve_rollout, electrical_backend=args.electrical_backend,
        envpool_threads=args.envpool_threads,
        progress_interval=args.log_interval,
    )
    print(json.dumps({k: v for k, v in report.items() if k not in
                      {'updates', 'episodes', 'sampled_scenarios', 'scenario_sampling_history'}}, indent=2))


if __name__ == '__main__':
    main()
