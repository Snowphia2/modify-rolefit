"""六场景×三仿真种子×四方法的冻结配对实验，独立子进程运行SUMO与模型API。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import time
from urllib.request import urlopen
from typing import Any, cast

from evaluate_ingolstadt21_frozen import default_policy
from mmarl.framework.core.runtime.plugins.core.snapshot.sources import capture_sources
from mmarl_custom.customized_envs.sumo_ingolstadt21.compensation import create_compensation
from mmarl_custom.customized_envs.sumo_ingolstadt21.disturbance_experiments import EXPERIMENTS, Experiment, experiment_specs
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21DTDEEnvConfig
from mmarl_custom.envs.sumo.compensation import CompensationSettings
from mmarl_custom.envs.sumo.evaluation import evaluate_episode
from mmarl_custom.world_models.traffic_compensation import CompensationConfig, CompensationMode

ROOT = Path(__file__).resolve().parents[1]
MODES: tuple[CompensationMode, ...] = ('ippo', 'persistence', 'fim-ode', 'odeformer')


def run_pair(scenario: Experiment, seed: int, output: str, port: int) -> list[dict[str, Any]]:
    folder = Path(output) / f'{scenario}_seed{seed}'
    folder.mkdir()
    specs = experiment_specs(scenario)
    service = None
    results = []
    env_vars = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='2')
    with (folder / 'model_service.log').open('w') as log:
        try:
            # 两个非模型组先运行；它们不依赖HTTP或额外模型环境。
            for mode in MODES:
                if mode == 'fim-ode':
                    ready = folder / 'model_service_ready.json'
                    service = subprocess.Popen([
                        'uv', 'run', '--no-project', '--python',
                        str(ROOT / 'outputs-2609/261023/numeric_dynamics_runtime/.venv/bin/python'),
                        'python', str(ROOT / 'script-2609/serve_disturbance_models.py'),
                        '--port', str(port), '--ready-file', str(ready),
                    ], cwd=ROOT, env=env_vars, stdout=log, stderr=log, start_new_session=True)
                    deadline = time.monotonic()+180
                    while True:
                        if service.poll() is not None:
                            raise RuntimeError(f'Model service exited, see {folder / "model_service.log"}')
                        if ready.exists():
                            try:
                                with urlopen(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                                    if set(json.load(response)['loaded_models']) == {'fim-ode', 'odeformer'}:
                                        break
                            except OSError:
                                pass
                        if time.monotonic() > deadline:
                            raise TimeoutError('Model warmup exceeded 180s')
                        time.sleep(.25)
                dest = folder / mode
                dest.mkdir()
                settings = CompensationSettings(controller=CompensationConfig(mode=mode), delay_s=60,
                                                api_url=f'http://127.0.0.1:{port}')
                modifier = partial(create_compensation, settings=settings)
                with (dest / 'python.log').open('w') as ep_log, redirect_stdout(ep_log), redirect_stderr(ep_log):
                    result = evaluate_episode('ippo_latest', seed, dest, 3600,
                        Ingolstadt21DTDEEnvConfig(playbook_specs=specs), default_policy('ippo_latest'), modifier)
                result.update(scenario=scenario, mode=mode, output=str(dest))
                results.append(result)
                (folder / 'results.json').write_text(json.dumps(results, indent=2))
            return results
        finally:
            if service is not None:
                # uv可能派生实际Python进程；结束整个本任务创建的进程组。
                import signal
                try:
                    os.killpg(service.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                service.wait(timeout=15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--seeds', type=int, nargs='+', default=[9001, 9002, 9003])
    parser.add_argument('--scenarios', nargs='+', choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument('--base-port', type=int, default=18300)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scenarios = cast(list[Experiment], args.scenarios)
    protocol = dict(scenarios={s: [asdict(spec) for spec in experiment_specs(s)] for s in scenarios},
        modes=MODES, seeds=args.seeds, seconds=3600, telemetry_delay_s=60,
        model_refresh_s=60, backlog_threshold=8, min_unserved_s=90,
        compensation_scope='J16 only; unchanged frozen IPPO', model_rng_seed=11,
        development_seeds_previously_used=True, independent_training_seeds=1,
        planned_episodes=len(scenarios)*len(args.seeds)*len(MODES))
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    capture_sources(output / 'entrypoint_snapshot', (),
                    (Path(__file__), ROOT / 'script-2609/serve_disturbance_models.py'))
    results, errors = [], []
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        jobs = {}
        for index, (scenario, seed) in enumerate((s, seed) for s in scenarios for seed in args.seeds):
            future = pool.submit(run_pair, scenario, seed, str(output), args.base_port+index)
            jobs[future] = (scenario, seed)
        for future in as_completed(jobs):
            scenario, seed = jobs[future]
            try:
                rows = future.result()
                results.extend(rows)
                print(f'Done {scenario}/seed{seed}: ' + ', '.join(
                    f'{r["mode"]} completed={r["completed"]} pending={r["end_pending"]}' for r in rows), flush=True)
            except Exception as error:
                errors.append(dict(scenario=scenario, seed=seed, error=repr(error)))
                print(f'FAILED {scenario}/seed{seed}: {error!r}', flush=True)
            (output / 'results.json').write_text(json.dumps(results, indent=2))
            (output / 'errors.json').write_text(json.dumps(errors, indent=2))
    if errors:
        raise RuntimeError(f'{len(errors)} paired jobs failed; see errors.json')
    print(f'Completed {len(results)} episodes: {output}', flush=True)


if __name__ == '__main__':
    main()
