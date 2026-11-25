#!/usr/bin/env python
"""SUMO 三阶段场景 rollout：balanced / 人工切换 / LLM 切换。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from harl.common.llm_role import LLMConfig
from harl.envs.sumo_llm.llm.sumo_llm_manager import PettingZooSumoLLMManager
from harl.envs.sumo_llm.stage import BaseStageSelector, build_sumo_stage_selector

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.sumo.sumo_stage_switch_common import (
    BALANCED_CHECKPOINT,
    STABILIZATION_STAGE_CHECKPOINT,
    EpisodeResult,
    PolicyBundle,
    REDISTRIBUTION_STAGE_CHECKPOINT,
    build_eval_harl_config,
    build_policy_bundle,
    collect_network_stats,
    count_problem_nodes,
    create_primary_runner,
    extract_llm_obses,
    load_checkpoint_config,
    resolve_checkpoint_dir,
    resolve_optional_checkpoint,
    resolve_output_dir,
    select_manual_policy_name,
    step_with_policy_name,
    summarize,
)

DEFAULT_LLM_MODEL = 'gpt-5.4'
DEFAULT_LLM_BASE_URL = 'https://api.gpt.ge/v1'


@dataclass
class StageController:
    current_stage: str
    min_hold_steps: int
    last_switch_step: int = 0

    def observe(self, target_stage: str, step_idx: int) -> tuple[str, bool]:
        if target_stage == self.current_stage:
            return self.current_stage, False
        if step_idx - self.last_switch_step < self.min_hold_steps:
            return self.current_stage, False
        self.current_stage = target_stage
        self.last_switch_step = step_idx
        return self.current_stage, True


@dataclass
class RolloutSummary:
    method: str
    output_dir: str
    episodes: int
    summary: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='SUMO 三阶段场景 rollout')
    parser.add_argument('--method', choices=['balanced', 'stage_switched', 'llm_stage_switched'], default='llm_stage_switched')
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--algo', default='mappo')
    parser.add_argument('--balanced-checkpoint', type=Path, default=BALANCED_CHECKPOINT)
    parser.add_argument('--redistribution-checkpoint', type=Path, default=REDISTRIBUTION_STAGE_CHECKPOINT)
    parser.add_argument('--stabilization-checkpoint', type=Path, default=STABILIZATION_STAGE_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--max-cycles', type=int, default=500)
    parser.add_argument('--normal-end', type=int, default=100)
    parser.add_argument('--surge-start', type=int, default=100)
    parser.add_argument('--delay-start', type=int, default=250)
    parser.add_argument('--delay-end', type=int, default=400)
    parser.add_argument('--continuous-rate', type=float, default=15.0)
    parser.add_argument('--delay-steps', type=int, default=2)
    parser.add_argument('--fault-trigger-interval', type=int, default=10)
    parser.add_argument('--faulty-ts-candidates', default='0,1,2,3,6,7,8')
    parser.add_argument('--llm-model', default=DEFAULT_LLM_MODEL)
    parser.add_argument('--llm-base-url', default=DEFAULT_LLM_BASE_URL)
    parser.add_argument('--stage-switch-llm-model', default=None)
    parser.add_argument('--stage-switch-llm-base-url', default=None)
    parser.add_argument('--llm-frequency', type=int, default=50)
    parser.add_argument('--llm-step-offset', type=int, default=20)
    parser.add_argument('--stage-selector-mode', choices=['llm'], default='llm')
    parser.add_argument('--min-stage-hold-steps', type=int, default=0)
    parser.add_argument('--initial-stage', choices=['balanced', 'redistribution', 'stabilization'], default='balanced')
    return parser.parse_args()


def setup_llm_env(model: str, base_url: str) -> None:
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        print('[ERROR] 缺少 OPENAI_API_KEY', file=sys.stderr)
        sys.exit(2)
    os.environ['OPENAI_MODEL'] = model
    os.environ['OPENAI_BASE_URL'] = base_url


def build_stage_switch_llm_config(args: argparse.Namespace) -> LLMConfig:
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        raise RuntimeError('OPENAI_API_KEY 未设置，无法初始化策略切换 LLM')
    return LLMConfig(
        model=args.stage_switch_llm_model or args.llm_model,
        api_key=api_key,
        base_url=args.stage_switch_llm_base_url or args.llm_base_url,
    )


def build_stage_selector_with_manager(
    args: argparse.Namespace,
    llm_manager: PettingZooSumoLLMManager,
) -> BaseStageSelector:
    if args.stage_selector_mode != 'llm':
        raise RuntimeError(f'不支持的 stage_selector_mode: {args.stage_selector_mode}')
    return build_sumo_stage_selector(llm_manager, build_stage_switch_llm_config(args))


def resolve_runtime_env(env: Any) -> Any:
    if hasattr(env, 'envs'):
        envs = getattr(env, 'envs')
        if envs:
            return envs[0]
    return env


def get_active_env(runner: Any) -> Any:
    eval_envs = getattr(runner, 'eval_envs', None)
    return eval_envs if eval_envs is not None else runner.envs


def get_active_env_num(runner: Any) -> int:
    eval_envs = getattr(runner, 'eval_envs', None)
    if eval_envs is not None:
        return int(runner.algo_args['eval']['n_eval_rollout_threads'])
    return int(runner.env_num)


def get_policy_env(runner: Any) -> Any:
    return get_active_env(runner)


def build_llm_manager(env: Any) -> PettingZooSumoLLMManager:
    env = resolve_runtime_env(env)
    if hasattr(env, 'llm_manager'):
        return env.llm_manager
    if not hasattr(env, 'cur_roles'):
        env.cur_roles = {}
    if not hasattr(env, 'confirmed_stage'):
        env.confirmed_stage = 'balanced'
    if not hasattr(env, 'target_stage'):
        env.target_stage = 'balanced'
    if not hasattr(env, 'last_stage_selector_output'):
        env.last_stage_selector_output = None

    library_env = getattr(env, 'library_env', None)
    if library_env is None:
        raise RuntimeError(f'当前环境不支持 SUMO LLM manager 挂接: {type(env).__name__}')
    return PettingZooSumoLLMManager(
        parent_env=env,
        env=library_env.env,
        real_env=library_env._get_sumo_pz_env(),
        llm_config=None,
    )


def set_stage_selector(env: Any, selector: Any | None) -> None:
    env = resolve_runtime_env(env)
    if hasattr(env, 'set_stage_selector'):
        env.set_stage_selector(selector)
    else:
        env.stage_selector = selector


def set_confirmed_stage(env: Any, stage: str) -> None:
    env = resolve_runtime_env(env)
    if hasattr(env, 'set_confirmed_stage'):
        env.set_confirmed_stage(stage)
    else:
        env.confirmed_stage = stage


def set_target_stage(env: Any, stage: str, selector_output: Any | None = None) -> None:
    env = resolve_runtime_env(env)
    if hasattr(env, 'set_target_stage'):
        env.set_target_stage(stage, selector_output)
    else:
        env.target_stage = stage
        env.last_stage_selector_output = selector_output


def should_fire_role_llm(args: argparse.Namespace, cur_step: int) -> bool:
    periodic_start = args.llm_frequency + args.llm_step_offset
    return cur_step >= periodic_start and (cur_step - args.llm_step_offset) % args.llm_frequency == 0


def resolve_stage_switch_log_path(output_dir: Path) -> Path:
    env_path = os.environ.get('STAGE_SWITCH_LLM_LOG_PATH')
    return Path(env_path) if env_path else output_dir / 'stage_switch_llm.jsonl'


def resolve_llm_trace_dir(output_dir: Path) -> Path:
    env_dir = os.environ.get('LLM_TRACE_DIR')
    return Path(env_dir) if env_dir else output_dir / 'llm_traces'


def write_llm_trace(
    trace_dir: Path,
    *,
    episode_idx: int,
    step_idx: int,
    llm_manager: PettingZooSumoLLMManager,
    selector_output: Any,
    confirmed_stage: str,
    switched: bool,
) -> None:
    trace_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'episode': episode_idx + 1,
        'step': step_idx,
        'roles': {agent_id: role.value for agent_id, role in sorted(llm_manager.parent_env.cur_roles.items())},
        'role_llm': {
            'tokens': llm_manager.token_usage,
            'time_sec': llm_manager.time_usage,
            'prompt': llm_manager.last_prompt,
            'response_raw': llm_manager.last_response_raw,
            # 'reasoning': llm_manager.last_reasoning,
        },
        'stage_llm': {
            'target_stage': selector_output.target_stage,
            # 'reasoning': getattr(selector_output, 'reasoning', ''),
            'tokens': getattr(selector_output, 'tokens', -1),
            'time_sec': getattr(selector_output, 'time_sec', -1.0),
            'prompt': getattr(selector_output, 'prompt', ''),
            'response_raw': getattr(selector_output, 'response_raw', ''),
        },
        'controller': {
            'confirmed_stage': confirmed_stage,
            'switched': switched,
        },
    }
    trace_path = trace_dir / f'episode_{episode_idx + 1:02d}_step_{step_idx:04d}.json'
    trace_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def init_policies(
    runner: Any,
    args: argparse.Namespace,
    single_cfg: dict[str, Any],
    double_cfg: dict[str, Any],
    single_dir: Path,
    double_dir: Path,
) -> dict[str, PolicyBundle]:
    return {
        'balanced': PolicyBundle(
            name='balanced',
            actor=runner.actor,
            recurrent_n=runner.recurrent_n,
            rnn_hidden_size=runner.rnn_hidden_size,
        ),
        'redistribution': build_policy_bundle(
            name='redistribution',
            algo=args.algo,
            models_dir=single_dir,
            raw_cfg=single_cfg,
            obs_spaces=get_policy_env(runner).observation_space,
            act_spaces=get_policy_env(runner).action_space,
            num_agents=runner.num_agents,
            device=runner.device,
        ),
        'stabilization': build_policy_bundle(
            name='stabilization',
            algo=args.algo,
            models_dir=double_dir,
            raw_cfg=double_cfg,
            obs_spaces=get_policy_env(runner).observation_space,
            act_spaces=get_policy_env(runner).action_space,
            num_agents=runner.num_agents,
            device=runner.device,
        ),
    }


def rollout(
    runner: Any,
    policies: dict[str, PolicyBundle],
    args: argparse.Namespace,
    output_dir: Path,
) -> RolloutSummary:
    env = get_active_env(runner)
    trace_dir = resolve_llm_trace_dir(output_dir)
    results: list[EpisodeResult] = []

    llm_manager = None
    stage_selector = None
    if args.method == 'llm_stage_switched':
        llm_manager = build_llm_manager(env)
        stage_selector = build_stage_selector_with_manager(args, llm_manager)
        set_stage_selector(env, stage_selector)

    for episode_idx in range(args.episodes):
        obs, _, available_actions = env.reset()
        if runner.manual_expand_dims:
            obs = np.expand_dims(np.array(obs), axis=0)
            if available_actions is not None:
                available_actions = np.expand_dims(np.array(available_actions), axis=0)

        runtime = {
            name: {
                'rnn_states': reset_runtime[0],
                'masks': reset_runtime[1],
            }
            for name, policy in policies.items()
            for reset_runtime in [policy.reset_runtime(get_active_env_num(runner), runner.num_agents)]
        }

        controller = StageController(
            current_stage=args.initial_stage,
            min_hold_steps=max(args.min_stage_hold_steps, 0),
        )
        set_confirmed_stage(env, controller.current_stage)
        current_stage = 'balanced' if args.method == 'balanced' else controller.current_stage
        stage_switches = 0
        episode_reward = 0.0
        max_problem_nodes = 0
        max_mean_queue = 0.0
        max_mean_density = 0.0
        final_mean_queue = 0.0
        final_mean_density = 0.0

        print(f'\n===== Episode {episode_idx + 1}/{args.episodes} =====')
        print(f'method={args.method} max_cycles={args.max_cycles}')

        for step_idx in range(args.max_cycles):
            if args.method == 'stage_switched':
                current_stage = select_manual_policy_name(step_idx, args)
            elif args.method == 'llm_stage_switched':
                assert llm_manager is not None and stage_selector is not None
                if should_fire_role_llm(args, step_idx):
                    llm_obses = extract_llm_obses(obs)
                    roles = llm_manager.execute_llm_all_agents(llm_obses, np.array([]))
                    selector_output = stage_selector.select_target_stage(
                        roles=roles,
                        current_stage=controller.current_stage,
                        step_idx=step_idx,
                        obses=llm_obses,
                    )
                    confirmed_stage, switched = controller.observe(selector_output.target_stage, step_idx)
                    set_target_stage(env, selector_output.target_stage, selector_output)
                    set_confirmed_stage(env, confirmed_stage)
                    current_stage = confirmed_stage
                    if switched:
                        stage_switches += 1
                    print(
                        f'[Episode {episode_idx + 1}] step={step_idx}: '
                        f'roles={ {k: v.value for k, v in roles.items()} } '
                        f'-> target_stage={selector_output.target_stage} '
                        f'-> confirmed_stage={confirmed_stage}'
                    )
                    write_llm_trace(
                        trace_dir,
                        episode_idx=episode_idx,
                        step_idx=step_idx,
                        llm_manager=llm_manager,
                        selector_output=selector_output,
                        confirmed_stage=confirmed_stage,
                        switched=switched,
                    )
                else:
                    current_stage = controller.current_stage

            if args.method != 'llm_stage_switched' and step_idx > 0:
                prev_stage = results[-1].final_stage if False else None
                _ = prev_stage

            next_obs, next_available_actions, reward_value, done, _infos = step_with_policy_name(
                runner,
                policies,
                runtime,
                obs,
                available_actions,
                current_stage,
            )
            obs = next_obs
            available_actions = next_available_actions
            episode_reward += reward_value

            if args.method == 'stage_switched':
                # 人工组把阶段变化记为切换次数
                if step_idx == 0:
                    last_stage = current_stage
                if step_idx > 0 and current_stage != last_stage:
                    stage_switches += 1
                    last_stage = current_stage
            stats = collect_network_stats(env)
            final_mean_queue = stats['mean_queue']
            final_mean_density = stats['mean_density']
            max_mean_queue = max(max_mean_queue, final_mean_queue)
            max_mean_density = max(max_mean_density, final_mean_density)
            if args.method == 'llm_stage_switched' and llm_manager is not None:
                max_problem_nodes = max(max_problem_nodes, count_problem_nodes(resolve_runtime_env(env).cur_roles))

            if done:
                steps_survived = step_idx + 1
                break
        else:
            steps_survived = args.max_cycles

        if args.method != 'llm_stage_switched':
            max_problem_nodes = 0
        results.append(
            EpisodeResult(
                method=args.method,
                episode_idx=episode_idx,
                seed=args.seed,
                steps_survived=steps_survived,
                episode_reward=episode_reward,
                stage_switches=stage_switches,
                final_stage=current_stage,
                max_problem_nodes=max_problem_nodes,
                max_mean_queue=max_mean_queue,
                max_mean_density=max_mean_density,
                final_mean_queue=final_mean_queue,
                final_mean_density=final_mean_density,
            )
        )
        print(
            f'[Episode {episode_idx + 1}] done steps={steps_survived} reward={episode_reward:.3f} '
            f'final_stage={current_stage} max_queue={max_mean_queue:.3f} max_density={max_mean_density:.3f}'
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = asdict(summarize(args.method, results))
    (output_dir / 'summary.json').write_text(
        json.dumps(
            {
                'config': vars(args),
                'episodes': [asdict(result) for result in results],
                'summary': summary,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding='utf-8',
    )
    return RolloutSummary(
        method=args.method,
        output_dir=str(output_dir),
        episodes=len(results),
        summary=summary,
    )


def main() -> None:
    args = parse_args()
    baseline_dir = resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = resolve_optional_checkpoint(args.redistribution_checkpoint, REDISTRIBUTION_STAGE_CHECKPOINT)
    double_dir = resolve_optional_checkpoint(args.stabilization_checkpoint, STABILIZATION_STAGE_CHECKPOINT)
    baseline_cfg = load_checkpoint_config(baseline_dir)
    single_cfg = load_checkpoint_config(single_dir)
    double_cfg = load_checkpoint_config(double_dir)
    output_dir = resolve_output_dir(args.output_dir, 'eval_rollout')

    if args.method == 'llm_stage_switched':
        setup_llm_env(args.llm_model, args.llm_base_url)
        os.environ.setdefault('STAGE_SWITCH_LLM_LOG_PATH', str(resolve_stage_switch_log_path(output_dir)))
        os.environ.setdefault('LLM_TRACE_DIR', str(resolve_llm_trace_dir(output_dir)))

    harl_cfg = build_eval_harl_config(
        args,
        baseline_dir,
        exp_name=f'sumo_{args.method}_rollout',
    )
    runner = create_primary_runner(
        args,
        baseline_cfg['algo_args'],
        harl_cfg['env_args'],
        baseline_dir,
        env_name=harl_cfg['args']['env'],
        exp_name=f'sumo_{args.method}_rollout',
        run_mode='eval',
        eval_threads=1,
    )
    try:
        policies = init_policies(runner, args, single_cfg, double_cfg, single_dir, double_dir)
        summary = rollout(runner, policies, args, output_dir)
    finally:
        runner.close()

    print('rollout outputs:')
    print(f'  output_dir: {summary.output_dir}')
    print(f'  summary   : {(Path(summary.output_dir) / "summary.json")}')
    if args.method == 'llm_stage_switched':
        print(f'  stage_llm : {os.environ.get("STAGE_SWITCH_LLM_LOG_PATH", "")})')
        print(f'  llm_trace : {os.environ.get("LLM_TRACE_DIR", "")}')


if __name__ == '__main__':
    main()
