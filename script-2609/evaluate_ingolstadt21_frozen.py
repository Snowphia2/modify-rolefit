"""冻结评估三套学习策略及原配时；不构造优化器、不更新参数。"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
import json
import multiprocessing
from pathlib import Path
from typing import Any


from functools import partial
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21EnvConfig, Ingolstadt21DTDEEnvConfig
from mmarl_custom.customized_envs.sumo_ingolstadt21.compensation import create_compensation
from mmarl_custom.envs.sumo.compensation import CompensationSettings
from mmarl_custom.envs.sumo.evaluation import evaluate_episode
from mmarl_custom.learning.frozen_policy import PolicySpec
from output_paths import dated_output

ROOT = Path(__file__).resolve().parents[1]
MAPPO = ROOT / 'outputs-2609/261029/ingolstadt21_mappo/261029/1219/56-015-sumo/train/result'
IPPO = ROOT / 'outputs-2609/261028/ingolstadt21_ippo_dtde/261028/1847/20-351-sumo/train/result'
POLICIES = {'mappo_best': MAPPO / 'models', 'mappo_latest': MAPPO / 'models/latest',
            'ippo_latest': IPPO / 'models/latest', 'fixed': None}


def evaluate_one(method: str, seed: int, destination: str, seconds: int) -> dict[str, Any]:
    output = Path(destination) / f'{method}_seed{seed}'
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'python.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
        return episode(method, seed, output, seconds)


def episode(method: str, seed: int, output: Path, seconds: int,
            diagnostics: bool = False, compensation: CompensationSettings | None = None,
            policy_spec: PolicySpec | None = None) -> dict[str, Any]:
    spec = policy_spec or default_policy(method)
    config = spec.config()
    local = config.get('env_args', {}).get('state_type') == 'FP'
    cfg = Ingolstadt21DTDEEnvConfig() if local else Ingolstadt21EnvConfig()
    modifier = None
    if compensation is not None:
        if method != 'ippo_latest' or not local:
            raise ValueError('Compensation requires the independent frozen IPPO policy')
        modifier = partial(create_compensation, settings=compensation)
    return evaluate_episode(method, seed, output, seconds, cfg, spec, modifier, diagnostics)


def default_policy(method: str) -> PolicySpec:
    checkpoint = POLICIES[method]
    return PolicySpec.from_checkpoint(checkpoint) if checkpoint is not None else PolicySpec(None, None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[9001, 9002, 9003])
    parser.add_argument('--methods', nargs='+', choices=list(POLICIES), default=list(POLICIES))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--output', type=Path, default=dated_output('ingolstadt21_frozen_evaluation'))
    args = parser.parse_args()
    if not 0 < args.seconds <= 3600 or args.seconds % 10 or args.workers < 1:
        parser.error('seconds须为10的倍数且不超过3600，workers为正数')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    (output / 'protocol.json').write_text(json.dumps(dict(seeds=args.seeds, methods=args.methods,
        seconds=args.seconds, deterministic=True, purpose='frozen_evaluation_no_model_selection'), indent=2))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(evaluate_one, method, seed, str(output), args.seconds)
                for method in args.methods for seed in args.seeds]
        for job in jobs:
            result = job.result()
            results.append(result)
            (output / 'results.json').write_text(json.dumps(results, indent=2))
            print(f'{result["method"]} seed{result["seed"]}: queue={result["controlled_queue_mean"]:.2f}, '
                  f'completed={result["completed"]}, remaining={result["end_running"]}', flush=True)
    print(output)


if __name__ == '__main__':
    main()
