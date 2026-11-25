#!/usr/bin/env python
"""MultiWalker 四阶段故障场景下 balanced / rule-based / llm-driven 三组对比评测。"""

from __future__ import annotations

import argparse
import os
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from statistics import mean
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.mw.mw_llm_stage_switched_rollout import (
    StageController,
    build_llm_manager,
    build_stage_selector_with_manager,
    extract_llm_obses,
    resolve_llm_trace_dir,
    resolve_stage_switch_log_path,
    setup_llm_env,
    write_llm_trace,
    build_llm_trigger,
    should_fire_role_llm,
)
from scripts.mw.mw_stage_switched_compare import (
    ANGLE_STABLE_THRESHOLD_DEG,
    DEFAULT_RESULTS_BASE,
    SURVIVAL_HORIZONS,
    EpisodeResult,
    MethodSummary,
    _angle_stable_ratio,
    _count_angle_stable_steps,
    create_primary_runner,
    get_active_pair,
    init_policies,
    load_checkpoint_config,
    resolve_checkpoint_dir,
)
from scripts.mw.mw_stage_switched_rollout import (
    BALANCED_CHECKPOINT,
    STABILIZATION_CHECKPOINT,
    REDISTRIBUTION_CHECKPOINT,
    build_env_args,
    select_policy_name,
)
from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import (
    PathManager,
)

DEFAULT_LLM_MODEL = 'gpt-5.4'
DEFAULT_LLM_BASE_URL = 'https://api.gpt.ge/v1'


@dataclass
class EpisodeResultWithTrace(EpisodeResult):
    llm_switches: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='四阶段故障场景下 balanced / rule-based / llm-driven 三组对比评测'
    )
    parser.add_argument('--episodes', type=int, default=20, help='评测 episode 数')
    parser.add_argument('--seed', type=int, default=1, help='基础随机种子')
    parser.add_argument('--algo', default='mappo', help='算法名')
    parser.add_argument(
        '--balanced-checkpoint',
        type=Path,
        default=BALANCED_CHECKPOINT,
        help='balanced checkpoint（models 目录或其父目录）',
    )
    parser.add_argument(
        '--redistribution-checkpoint',
        type=Path,
        default=REDISTRIBUTION_CHECKPOINT,
        help='单故障 checkpoint（models 目录或其父目录）',
    )
    parser.add_argument(
        '--stabilization-checkpoint',
        type=Path,
        default=STABILIZATION_CHECKPOINT,
        help='双故障 checkpoint（models 目录或其父目录）',
    )
    parser.add_argument(
        '--pair',
        type=str,
        default='random',
        help='故障 pair，默认 random；也可指定为 1,2 这种固定 pair',
    )
    parser.add_argument('--max-cycles', type=int, default=1000, help='单回合最大步数')
    parser.add_argument('--primary-start', type=int, default=250)
    parser.add_argument('--primary-end', type=int, default=800)
    parser.add_argument('--secondary-start', type=int, default=500)
    parser.add_argument('--secondary-end', type=int, default=700)
    parser.add_argument('--primary-reduction', type=float, default=0.2)
    parser.add_argument('--secondary-reduction', type=float, default=0.45)
    parser.add_argument(
        '--angle-threshold-deg',
        type=float,
        default=5.0,
        help='SR 的 payload 倾角阈值（度）',
    )
    parser.add_argument(
        '--llm-model',
        default=DEFAULT_LLM_MODEL,
        help='LLM 模型名；覆盖脚本顶部默认值',
    )
    parser.add_argument(
        '--llm-base-url',
        default=DEFAULT_LLM_BASE_URL,
        help='LLM API 端点；覆盖脚本顶部默认值',
    )
    parser.add_argument(
        '--llm-frequency',
        type=int,
        default=100,
        help='每多少 env step 触发一次 LLM 角色分类',
    )
    parser.add_argument(
        '--llm-step-offset',
        type=int,
        default=20,
        help='固定周期调用的步偏移；默认 frequency=100 时在 120,220,320... 调用',
    )
    parser.add_argument(
        '--stage-selector-mode',
        choices=['llm', 'rule_by_problem_count'],
        default='llm',
        help='roles -> target_stage 的路由方式',
    )
    parser.add_argument(
        '--disable-role-llm',
        action='store_true',
        help='关闭第一个角色分配 LLM；stage-switch 侧将收到“没有获取，请根据已知情况判断工况”',
    )
    parser.add_argument(
        '--disable-stage-switch-llm',
        action='store_true',
        help='关闭第二个 stage-switch LLM；改用人工规则：问题节点数=1 用 redistribution，>=2 用 stabilization，否则 balanced',
    )
    parser.add_argument(
        '--enable-heuristic',
        action='store_true',
        help='加入零 LLM 的物理启发式策略切换组；检查时刻与 LLM 相同',
    )
    parser.add_argument(
        '--llm-trigger-angle-rad',
        type=float,
        default=0.1,
        help='|package.angle| 达到该阈值时，额外补调一次 LLM（取绝对值）',
    )
    parser.add_argument(
        '--llm-trigger-detach-coverage',
        type=float,
        default=0.05,
        help='support_coverage 低于该阈值，或已脱出包裹边缘时，额外补调一次 LLM',
    )
    parser.add_argument(
        '--llm-trigger-cooldown',
        type=int,
        default=20,
        help='补充触发后的冷却步数，避免连续高频调用 LLM',
    )
    parser.add_argument(
        '--llm-trigger-mode',
        choices=['off', 'hybrid'],
        default='off',
        help='是否启用额外 trigger 触发；off=仅固定时机，hybrid=固定时机+trigger',
    )
    parser.add_argument(
        '--stage-switch-llm-model',
        default=None,
        help='策略切换 LLM 模型名；不传则复用 --llm-model',
    )
    parser.add_argument(
        '--stage-switch-llm-base-url',
        default=None,
        help='策略切换 LLM API 端点；不传则复用 --llm-base-url',
    )
    parser.add_argument(
        '--stage-confirmations',
        type=int,
        default=1,
        help='同一 target 连续命中几次后才真正切 stage',
    )
    parser.add_argument(
        '--min-stage-hold-steps',
        type=int,
        default=0,
        help='一次切换后至少维持多少步，避免 stage 抖动',
    )
    parser.add_argument(
        '--initial-stage',
        choices=['balanced', 'redistribution', 'stabilization'],
        default='balanced',
        help='LLM 组 episode 开始时使用哪套策略',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=None,
        help='输出目录；不传则自动生成到 sources/new_arch/results/.../compare/result/',
    )
    return parser.parse_args()


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    run_group = PathManager.generate_run_group('pettingzoo_mw')
    return DEFAULT_RESULTS_BASE / run_group / 'compare' / 'result'


def step_with_policy_name(
    runner: Any,
    policies: dict[str, Any],
    runtime: dict[str, dict[str, np.ndarray]],
    obs: np.ndarray,
    available_actions: np.ndarray | None,
    policy_name: str,
) -> tuple[np.ndarray, np.ndarray | None, float, bool]:
    bundle = policies[policy_name]
    bundle_runtime = runtime[bundle.name]
    rnn_states = bundle_runtime['rnn_states']
    masks = bundle_runtime['masks']

    actions_collector = []
    for agent_id in range(runner.num_agents):
        action, next_rnn_state = bundle.actor[agent_id].act(
            obs[:, agent_id],
            rnn_states[:, agent_id],
            masks[:, agent_id],
            available_actions[:, agent_id]
            if available_actions is not None and available_actions[0] is not None
            else None,
            deterministic=True,
        )
        rnn_states[:, agent_id] = next_rnn_state.detach().cpu().numpy()
        actions_collector.append(action.detach().cpu().numpy())

    actions = np.array(actions_collector).transpose(1, 0, 2)
    actions = np.clip(actions, -1.0, 1.0)

    if runner.manual_expand_dims:
        next_obs, _, rewards, dones, _, next_available_actions = runner.envs.step(actions[0])
        reward_value = float(np.asarray(rewards[0][0]).reshape(-1)[0])
        done = bool(dones[0])
        next_obs = np.expand_dims(np.array(next_obs), axis=0)
        if next_available_actions is not None:
            next_available_actions = np.expand_dims(
                np.array(next_available_actions),
                axis=0,
            )
    else:
        next_obs, _, rewards, dones, _, next_available_actions = runner.envs.step(actions)
        reward_value = float(np.asarray(rewards[0][0][0]).reshape(-1)[0])
        done = bool(dones[0][0])

    return next_obs, next_available_actions, reward_value, done


def evaluate_method(
    method: str,
    args: argparse.Namespace,
    baseline_cfg: dict[str, Any],
    single_cfg: dict[str, Any],
    double_cfg: dict[str, Any],
    baseline_dir: Path,
    single_dir: Path,
    double_dir: Path,
    llm_trace_dir: Path,
) -> list[EpisodeResultWithTrace]:
    env_args = build_env_args(args)
    runner = create_primary_runner(args, baseline_cfg['algo_args'], env_args, baseline_dir)
    results: list[EpisodeResultWithTrace] = []

    try:
        policies = init_policies(runner, args, single_cfg, double_cfg, single_dir, double_dir)
        llm_manager = build_llm_manager(runner.envs) if method == 'llm_stage_switched' else None
        if method == 'llm_stage_switched':
            assert llm_manager is not None
            stage_selector = build_stage_selector_with_manager(args, llm_manager)
        else:
            stage_selector = None

        for episode_idx in range(args.episodes):
            obs, _, available_actions = runner.envs.reset()
            if runner.manual_expand_dims:
                obs = np.expand_dims(np.array(obs), axis=0)
                if available_actions is not None:
                    available_actions = np.expand_dims(
                        np.array(available_actions),
                        axis=0,
                    )

            runtime = {
                name: {
                    'rnn_states': reset_runtime[0],
                    'masks': reset_runtime[1],
                }
                for name, policy in policies.items()
                for reset_runtime in [policy.reset_runtime(runner.env_num, runner.num_agents)]
            }

            controller = None
            llm_switches = 0
            if method in {'llm_stage_switched', 'heuristic_stage_switched'}:
                controller = StageController(
                    current_stage=args.initial_stage,
                    confirm_hits=max(args.stage_confirmations, 1),
                    min_hold_steps=max(args.min_stage_hold_steps, 0),
                )
                llm_trigger = build_llm_trigger(args)
                last_llm_step: int | None = None

            root_env = runner.envs.root_env
            pair = get_active_pair(runner.envs)
            package_x_start = float(root_env.package.position.x)
            episode_reward = 0.0
            steps_survived = 0
            max_abs_angle_deg = abs(float(np.rad2deg(root_env.package.angle)))
            fallen = bool(np.any(root_env.fallen_walkers))
            game_over = bool(root_env.game_over)
            angle_violation = max_abs_angle_deg >= args.angle_threshold_deg
            angle_below_threshold_counts = {horizon: 0 for horizon in SURVIVAL_HORIZONS}

            for step_idx in range(args.max_cycles):
                if method == 'balanced':
                    policy_name = 'balanced'
                elif method == 'stage_switched':
                    policy_name = select_policy_name(step_idx, args)
                else:
                    assert controller is not None
                    policy_name = controller.current_stage

                obs, available_actions, reward_value, done = step_with_policy_name(
                    runner,
                    policies,
                    runtime,
                    obs,
                    available_actions,
                    policy_name,
                )
                root_env = runner.envs.root_env
                steps_survived = step_idx + 1
                episode_reward += reward_value

                if method in {'llm_stage_switched', 'heuristic_stage_switched'}:
                    assert llm_manager is not None
                    assert controller is not None
                    assert stage_selector is not None
                    cur_step = int(getattr(runner.envs, 'cur_step', step_idx + 1))
                    llm_obses = extract_llm_obses(obs)
                    llm_fired, llm_fire_reason, trigger_decision = should_fire_role_llm(
                        args,
                        llm_trigger,
                        llm_manager,
                        llm_obses,
                        cur_step,
                        last_llm_step,
                    )
                    if llm_fired:
                        if method == 'heuristic_stage_switched' or args.disable_role_llm:
                            roles = {}
                        else:
                            roles = llm_manager.execute_llm_all_agents(
                                llm_obses,
                                np.array([]),
                            )
                        last_llm_step = cur_step
                        previous_stage = controller.current_stage
                        selector_output = stage_selector.select_target_stage(
                            roles,
                            controller.current_stage,
                            cur_step,
                            llm_obses,
                        )
                        confirmed_stage, switched = controller.observe(
                            selector_output.target_stage,
                            cur_step,
                        )
                        trace_path = write_llm_trace(
                                llm_trace_dir,
                                episode_idx=episode_idx,
                                step_idx=cur_step,
                                llm_manager=llm_manager,
                                selector_output=selector_output,
                                confirmed_stage=confirmed_stage,
                                switched=switched,
                                selector_mode=stage_selector.mode,
                                llm_fire_reason=llm_fire_reason,
                                trigger_decision=trigger_decision,
                            )
                        print(
                            f'[compare][Episode {episode_idx + 1}] '
                            f'method={method} step={cur_step}: fire={llm_fire_reason} '
                            f'roles={ {k: v.value for k, v in roles.items()} } '
                            f'-> target_stage={selector_output.target_stage} '
                            f'-> confirmed_stage={controller.current_stage} '
                            f'(switched={switched}, selector={stage_selector.mode})'
                        )
                        print(
                            f'[compare][Episode {episode_idx + 1}] '
                            f'method={method} step={cur_step}: llm_trace={trace_path}'
                        )
                        # compare 当前不获取、不打印策略 LLM 的 reasoning。
                        # if selector_output.reasoning:
                        #     print(
                        #         f'[compare][Episode {episode_idx + 1}] '
                        #         f'method={method} step={cur_step}: '
                        #         f'stage_reasoning={selector_output.reasoning}'
                        #     )
                        if switched and previous_stage != controller.current_stage:
                            llm_switches += 1

                angle_deg = abs(float(np.rad2deg(root_env.package.angle)))
                _count_angle_stable_steps(
                    angle_below_threshold_counts,
                    step_count=steps_survived,
                    angle_deg=angle_deg,
                )
                max_abs_angle_deg = max(max_abs_angle_deg, angle_deg)
                angle_violation = angle_violation or angle_deg >= args.angle_threshold_deg
                fallen = fallen or bool(np.any(root_env.fallen_walkers))
                game_over = game_over or bool(root_env.game_over)

                if done:
                    break

            ltsr = int(steps_survived >= args.max_cycles)
            sr = int(ltsr == 1 and not angle_violation and not fallen and not game_over)
            package_dx = float(root_env.package.position.x) - package_x_start
            results.append(
                EpisodeResultWithTrace(
                    method=method,
                    episode_idx=episode_idx,
                    seed=args.seed,
                    pair=pair,
                    steps_survived=steps_survived,
                    ltsr=ltsr,
                    sr=sr,
                    episode_reward=episode_reward,
                    package_dx=package_dx,
                    max_abs_package_angle_deg=max_abs_angle_deg,
                    angle_threshold_deg=args.angle_threshold_deg,
                    fallen=int(fallen),
                    game_over=int(game_over),
                    angle_below_5deg_steps_500=angle_below_threshold_counts[500],
                    angle_below_5deg_steps_600=angle_below_threshold_counts[600],
                    angle_below_5deg_steps_700=angle_below_threshold_counts[700],
                    angle_below_5deg_steps_800=angle_below_threshold_counts[800],
                    llm_switches=llm_switches,
                )
            )
    finally:
        runner.close()

    return results



def summarize_trace(method: str, results: list[EpisodeResultWithTrace]) -> MethodSummary:
    return MethodSummary(
        method=method,
        episodes=len(results),
        ltsr_rate=mean(r.ltsr for r in results),
        sr_rate=mean(r.sr for r in results),
        mean_reward=mean(r.episode_reward for r in results),
        mean_steps=mean(r.steps_survived for r in results),
        mean_package_dx=mean(r.package_dx for r in results),
        mean_max_abs_package_angle_deg=mean(r.max_abs_package_angle_deg for r in results),
        survival_at_500=mean(int(r.steps_survived >= 500) for r in results),
        survival_at_600=mean(int(r.steps_survived >= 600) for r in results),
        survival_at_700=mean(int(r.steps_survived >= 700) for r in results),
        survival_at_800=mean(int(r.steps_survived >= 800) for r in results),
        angle_stable_ratio_at_500_5deg=_angle_stable_ratio(results, 500),
        angle_stable_ratio_at_600_5deg=_angle_stable_ratio(results, 600),
        angle_stable_ratio_at_700_5deg=_angle_stable_ratio(results, 700),
        angle_stable_ratio_at_800_5deg=_angle_stable_ratio(results, 800),
    )

def build_delta(a: MethodSummary, b: MethodSummary) -> dict[str, float]:
    return {
        'ltsr_rate': b.ltsr_rate - a.ltsr_rate,
        'sr_rate': b.sr_rate - a.sr_rate,
        'mean_reward': b.mean_reward - a.mean_reward,
        'mean_steps': b.mean_steps - a.mean_steps,
        'mean_package_dx': b.mean_package_dx - a.mean_package_dx,
        'survival_at_500': b.survival_at_500 - a.survival_at_500,
        'survival_at_600': b.survival_at_600 - a.survival_at_600,
        'survival_at_700': b.survival_at_700 - a.survival_at_700,
        'survival_at_800': b.survival_at_800 - a.survival_at_800,
        'angle_stable_ratio_at_500_5deg': b.angle_stable_ratio_at_500_5deg - a.angle_stable_ratio_at_500_5deg,
        'angle_stable_ratio_at_600_5deg': b.angle_stable_ratio_at_600_5deg - a.angle_stable_ratio_at_600_5deg,
        'angle_stable_ratio_at_700_5deg': b.angle_stable_ratio_at_700_5deg - a.angle_stable_ratio_at_700_5deg,
        'angle_stable_ratio_at_800_5deg': b.angle_stable_ratio_at_800_5deg - a.angle_stable_ratio_at_800_5deg,
    }


def write_outputs(
    output_dir: Path,
    args: argparse.Namespace,
    baseline_results: list[EpisodeResultWithTrace],
    stage_results: list[EpisodeResultWithTrace],
    llm_results: list[EpisodeResultWithTrace],
    heuristic_results: list[EpisodeResultWithTrace] | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_summary = asdict(summarize_trace('balanced', baseline_results))
    stage_summary = asdict(summarize_trace('stage_switched', stage_results))
    heuristic_results = heuristic_results or []
    heuristic_summary = (
        asdict(summarize_trace('heuristic_stage_switched', heuristic_results))
        if heuristic_results
        else None
    )
    llm_summary = asdict(summarize_trace('llm_stage_switched', llm_results))
    llm_summary['mean_llm_switches'] = mean(r.llm_switches for r in llm_results)

    summary: dict[str, Any] = {
        'config': {
            'stage_switch_log_path': os.environ.get('STAGE_SWITCH_LLM_LOG_PATH', ''),
            'episodes': args.episodes,
            'seed': args.seed,
            'pair': args.pair,
            'max_cycles': args.max_cycles,
            'primary_window': [args.primary_start, args.primary_end],
            'secondary_window': [args.secondary_start, args.secondary_end],
            'primary_reduction': args.primary_reduction,
            'secondary_reduction': args.secondary_reduction,
            'angle_threshold_deg': args.angle_threshold_deg,
            'llm_model': args.llm_model,
            'llm_base_url': args.llm_base_url,
            'llm_frequency': args.llm_frequency,
            'llm_step_offset': args.llm_step_offset,
            'llm_trigger_mode': args.llm_trigger_mode,
            'llm_trigger_angle_rad': args.llm_trigger_angle_rad,
            'llm_trigger_detach_coverage': args.llm_trigger_detach_coverage,
            'llm_trigger_cooldown': args.llm_trigger_cooldown,
            'stage_selector_mode': args.stage_selector_mode,
            'stage_switch_llm_model': args.stage_switch_llm_model or args.llm_model,
            'stage_switch_llm_base_url': args.stage_switch_llm_base_url or args.llm_base_url,
            'initial_stage': args.initial_stage,
            'disable_role_llm': args.disable_role_llm,
            'disable_stage_switch_llm': args.disable_stage_switch_llm,
            'balanced_checkpoint': str(resolve_checkpoint_dir(args.balanced_checkpoint)),
            'redistribution_checkpoint': str(resolve_checkpoint_dir(args.redistribution_checkpoint)),
            'stabilization_checkpoint': str(resolve_checkpoint_dir(args.stabilization_checkpoint)),
        },
        'metric_definition': {
            'ltsr': 'episode 跑满 max_cycles 记为 1，否则为 0',
            'sr': '在 LTSR=1 基础上，且全过程 payload |angle| < 阈值、无 fallen walker、无 game_over',
            'survival_at_x': 'episode 跑到至少 X 步的比例，当前输出 X=500/600/700/800',
            'angle_stable_ratio_at_x_5deg': f'对所有 episode 统计；前 X 步里 payload |angle| < {ANGLE_STABLE_THRESHOLD_DEG:.0f}° 的步数占比。若 episode 未活到 X 步，则后续步按 0 计入，再对所有 episode 取平均',
        },
        'methods': {
            'balanced': baseline_summary,
            'stage_switched': stage_summary,
            'llm_stage_switched': llm_summary,
            **({'heuristic_stage_switched': heuristic_summary} if heuristic_summary else {}),
        },
        'delta': {
            'baseline_to_stage_switched': build_delta(
                summarize_trace('balanced', baseline_results),
                summarize_trace('stage_switched', stage_results),
            ),
            'baseline_to_llm_stage_switched': build_delta(
                summarize_trace('balanced', baseline_results),
                summarize_trace('llm_stage_switched', llm_results),
            ),
            'stage_switched_to_llm_stage_switched': build_delta(
                summarize_trace('stage_switched', stage_results),
                summarize_trace('llm_stage_switched', llm_results),
            ),
        },
    }

    summary_path = output_dir / 'summary.json'
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    csv_path = output_dir / 'episode_metrics.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(baseline_results[0]).keys()))
        writer.writeheader()
        for row in baseline_results + stage_results + heuristic_results + llm_results:
            writer.writerow(asdict(row))

    md_path = output_dir / 'summary.md'
    md_lines = [
        '# Three-Way Stage-Switched Compare',
        '',
        f'- output_dir: `{output_dir}`',
        f'- episodes: `{args.episodes}`',
        f'- pair: `{args.pair}`',
        f'- angle_threshold_deg: `{args.angle_threshold_deg}`',
        f'- llm_frequency: `{args.llm_frequency}`',
        f'- llm_step_offset: `{args.llm_step_offset}`',
        f'- llm_trigger_mode: `{args.llm_trigger_mode}`',
        '',
        '| method | LTSR | SR | mean reward | mean steps | mean package dx | mean max |',
        '|---|---:|---:|---:|---:|---:|---:|',
        (
            f"| balanced | {baseline_summary['ltsr_rate']:.3f} | "
            f"{baseline_summary['sr_rate']:.3f} | "
            f"{baseline_summary['mean_reward']:.3f} | "
            f"{baseline_summary['mean_steps']:.1f} | "
            f"{baseline_summary['mean_package_dx']:.3f} | "
            f"{baseline_summary['mean_max_abs_package_angle_deg']:.3f} |"
        ),
        (
            f"| stage_switched | {stage_summary['ltsr_rate']:.3f} | "
            f"{stage_summary['sr_rate']:.3f} | "
            f"{stage_summary['mean_reward']:.3f} | "
            f"{stage_summary['mean_steps']:.1f} | "
            f"{stage_summary['mean_package_dx']:.3f} | "
            f"{stage_summary['mean_max_abs_package_angle_deg']:.3f} |"
        ),
        (
            f"| llm_stage_switched | {llm_summary['ltsr_rate']:.3f} | "
            f"{llm_summary['sr_rate']:.3f} | "
            f"{llm_summary['mean_reward']:.3f} | "
            f"{llm_summary['mean_steps']:.1f} | "
            f"{llm_summary['mean_package_dx']:.3f} | "
            f"{llm_summary['mean_max_abs_package_angle_deg']:.3f} |"
        ),
        '',
        f"- stage vs balanced: SR `{summary['delta']['baseline_to_stage_switched']['sr_rate']:.3f}`, LTSR `{summary['delta']['baseline_to_stage_switched']['ltsr_rate']:.3f}`",
        f"- llm vs balanced: SR `{summary['delta']['baseline_to_llm_stage_switched']['sr_rate']:.3f}`, LTSR `{summary['delta']['baseline_to_llm_stage_switched']['ltsr_rate']:.3f}`",
        f"- llm vs stage: SR `{summary['delta']['stage_switched_to_llm_stage_switched']['sr_rate']:.3f}`, LTSR `{summary['delta']['stage_switched_to_llm_stage_switched']['ltsr_rate']:.3f}`",
    ]
    md_path.write_text('\n'.join(md_lines), encoding='utf-8')

    print(f'three-way compare outputs: {output_dir}')
    print(f'  - {summary_path}')
    print(f'  - {csv_path}')
    print(f'  - {md_path}')


def main() -> None:
    args = parse_args()
    setup_llm_env(args.llm_model, args.llm_base_url)
    output_dir = resolve_output_dir(args)
    args.output_dir = output_dir
    stage_switch_log_path = resolve_stage_switch_log_path(args, None)
    os.environ.setdefault('STAGE_SWITCH_LLM_LOG_PATH', str(stage_switch_log_path))
    llm_trace_dir = resolve_llm_trace_dir(args, None)
    os.environ.setdefault('LLM_TRACE_DIR', str(llm_trace_dir))
    print(f'stage_switch_log_path: {os.environ["STAGE_SWITCH_LLM_LOG_PATH"]}')
    print(f'llm_trace_dir: {os.environ["LLM_TRACE_DIR"]}')
    baseline_dir = resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = resolve_checkpoint_dir(args.stabilization_checkpoint)
    baseline_cfg = load_checkpoint_config(baseline_dir)
    single_cfg = load_checkpoint_config(single_dir)
    double_cfg = load_checkpoint_config(double_dir)

    baseline_results = evaluate_method(
        'balanced',
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
        llm_trace_dir,
    )
    stage_results = evaluate_method(
        'stage_switched',
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
        llm_trace_dir,
    )
    heuristic_results = []
    if args.enable_heuristic:
        heuristic_results = evaluate_method(
            'heuristic_stage_switched',
            args,
            baseline_cfg,
            single_cfg,
            double_cfg,
            baseline_dir,
            single_dir,
            double_dir,
            llm_trace_dir / 'heuristic_traces',
        )
    llm_results = evaluate_method(
        'llm_stage_switched',
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
        llm_trace_dir,
    )
    write_outputs(output_dir, args, baseline_results, stage_results, llm_results, heuristic_results)


if __name__ == '__main__':
    main()
