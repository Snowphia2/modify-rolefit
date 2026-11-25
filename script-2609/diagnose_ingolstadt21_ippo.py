"""保持IPPO策略不变，两次重复评估并增加只读堵塞诊断。"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
import json
import multiprocessing
from pathlib import Path

from evaluate_ingolstadt21_frozen import episode
from output_paths import dated_output


def run(seed: int, root: str, seconds: int) -> dict:
    output = Path(root) / f'ippo_seed{seed}'
    output.mkdir()
    with (output / 'python.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
        return episode('ippo_latest', seed, output, seconds, diagnostics=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[9001, 9003])
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--output', type=Path, default=dated_output('ingolstadt21_ippo_congestion_diagnostics'))
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600 or args.seconds % 10:
        parser.error('seconds必须是10的倍数且不超过3600')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'protocol.json').write_text(json.dumps(dict(seeds=args.seeds, seconds=args.seconds,
        method='frozen_IPPO', reward_changed=False, training_performed=False), indent=2))
    for name in ('diagnose_ingolstadt21_ippo.py', 'ingolstadt21_diagnostics.py', 'evaluate_ingolstadt21_frozen.py'):
        source = Path(__file__).with_name(name)
        (args.output / name).write_bytes(source.read_bytes())
    with ProcessPoolExecutor(max_workers=min(2, len(args.seeds)), mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(run, seed, str(args.output), args.seconds) for seed in args.seeds]
        results = []
        for job in jobs:
            result = job.result()
            results.append(result)
            print(f'seed{result["seed"]}: completed={result["completed"]}, pending={result["end_pending"]}', flush=True)
            (args.output / 'results.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
