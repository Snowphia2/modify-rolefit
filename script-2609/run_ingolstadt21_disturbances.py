"""在21路网运行独立/组合扰动，复用冻结IPPO与原有预测补偿接口。"""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import json
from pathlib import Path
from typing import cast

from evaluate_ingolstadt21_frozen import default_policy
from output_paths import dated_output
from mmarl_custom.customized_envs.sumo_ingolstadt21.compensation import create_compensation
from mmarl_custom.customized_envs.sumo_ingolstadt21.disturbances import Scenario, preset
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21DTDEEnvConfig
from mmarl_custom.envs.sumo.compensation import CompensationSettings
from mmarl_custom.envs.sumo.evaluation import evaluate_episode
from mmarl_custom.world_models.traffic_compensation import CompensationConfig, CompensationMode
from mmarl.framework.core.runtime.plugins.core.snapshot.sources import capture_sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', nargs='+', choices=['normal', 'surge', 'slowdown', 'closure', 'multi'],
                        default=['surge', 'slowdown', 'closure'])
    parser.add_argument('--modes', nargs='+', choices=['fixed', 'ippo', 'persistence', 'fim-ode', 'odeformer'], default=['ippo'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[9001])
    parser.add_argument('--seconds', type=int, default=3600)
    parser.add_argument('--start', type=int, default=900, help='回合开始后的仿真秒')
    parser.add_argument('--end', type=int, default=1500)
    parser.add_argument('--api-url', default='http://127.0.0.1:8012')
    parser.add_argument('--output', type=Path, default=dated_output('ingolstadt21_disturbances'))
    args = parser.parse_args()
    if not (0 <= args.start < args.end <= args.seconds <= 3600) or any(t % 10 for t in [args.start, args.end, args.seconds]):
        parser.error('Require 0 <= start < end <= seconds <= 3600, all aligned to 10s')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_text(json.dumps(vars(args), default=str, indent=2))
    capture_sources(output / 'entrypoint_snapshot', (), (Path(__file__),))
    results = []
    for scenario in args.scenarios:
        specs = [] if scenario == 'normal' else [preset(cast(Scenario, scenario), start_s=args.start, end_s=args.end)]
        for seed in args.seeds:
            for mode in args.modes:
                folder = output / f'{scenario}_{mode}_seed{seed}'
                folder.mkdir()
                cfg = Ingolstadt21DTDEEnvConfig(playbook_specs=specs)
                method = 'fixed' if mode == 'fixed' else 'ippo_latest'
                modifier = None
                if mode not in ('fixed', 'ippo'):
                    settings = CompensationSettings(
                        controller=CompensationConfig(mode=cast(CompensationMode, mode)),
                        delay_s=60, api_url=args.api_url,
                    )
                    modifier = partial(create_compensation, settings=settings)
                print(f'Start {scenario}/{mode}/seed{seed}', flush=True)
                with (folder / 'python.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
                    result = evaluate_episode(method, seed, folder, args.seconds, cfg, default_policy(method), modifier)
                result.update(scenario=scenario, mode=mode)
                results.append(result)
                (output / 'results.json').write_text(json.dumps(results, indent=2))
                print(f'completed={result["completed"]}, pending={result["end_pending"]}', flush=True)
    print(output)


if __name__ == '__main__':
    main()
