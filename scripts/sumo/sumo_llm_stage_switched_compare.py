#!/usr/bin/env python
"""SUMO 三阶段场景 compare：balanced / 人工切换 / LLM 切换。"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict
from pathlib import Path
import sys
from typing import Any

import numpy as np
from harl.envs.sumo_llm.llm.sumo_llm_manager import PettingZooSumoLLMManager
from harl.envs.sumo_llm.stage import BaseStageSelector, build_sumo_stage_selector
from mmarl.framework.core.env.plugins.core.metrics.statistics import statistics_dicts

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.sumo.sumo_heuristic_stage_switch import (
    select_heuristic_stage,
    should_fire_heuristic,
)
from scripts.sumo.sumo_llm_stage_switched_rollout import (
    StageController,
    build_llm_manager,
    build_stage_switch_llm_config,
    get_active_env,
    get_active_env_num,
    get_policy_env,
    resolve_runtime_env,
    set_confirmed_stage,
    set_stage_selector,
    set_target_stage,
    setup_llm_env,
    should_fire_role_llm,
)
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
    get_sumo_root_env,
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
SYSTEM_WAIT_FREQ_ARGS = {'start_at': 0, 'end_at': 10000, 'step': 500}
SUMMARY_THRESHOLD_KEYS = [
    'system_total_waiting_time > 500',
    'system_total_waiting_time > 1000',
    'system_total_waiting_time > 2000',
    'system_total_waiting_time > 3000',
    'system_total_waiting_time > 4000',
    'system_total_waiting_time > 5000',
    'system_total_waiting_time > 6000',
    'system_total_waiting_time > 7000',
    'system_total_waiting_time > 8000',
    'system_total_waiting_time > 9000',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='SUMO 三阶段场景 compare')
    parser.add_argument('--episodes', type=int, default=10)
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
    parser.add_argument('--disable-role-llm', action='store_true', help='关闭角色 LLM；阶段 LLM 将收到角色未分配提示')
    parser.add_argument('--disable-stage-switch-llm', action='store_true', help='关闭阶段 LLM；按问题节点数规则切换')
    parser.add_argument('--min-stage-hold-steps', type=int, default=0)
    parser.add_argument('--initial-stage', choices=['balanced', 'redistribution', 'stabilization'], default='balanced')
    return parser.parse_args()
    parser.add_argument(
        '--emergency-queue-threshold',
        type=float,
        default=0.50,
        help='任一入向方向排队比例达到该值时，该路口记为紧急（0~1）',
    )
    parser.add_argument('--heuristic-frequency', type=int, default=50)
    parser.add_argument('--heuristic-step-offset', type=int, default=20)


def build_stage_selector_with_manager(
    args: argparse.Namespace,
    llm_manager: PettingZooSumoLLMManager,
) -> BaseStageSelector:
    mode = "rule_by_problem_count" if args.disable_stage_switch_llm else args.stage_selector_mode
    if mode == "llm":
        return build_sumo_stage_selector(
            llm_manager, build_stage_switch_llm_config(args), mode=mode
        )
    return build_sumo_stage_selector(llm_manager, None, mode=mode)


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


def collect_compare_step_metrics(
    env: Any,
    infos: list[dict[str, Any]] | None,
    *,
    congested_waiting_time_threshold: float,
) -> tuple[dict[str, float | None], dict[str, float]]:
    root_env = get_sumo_root_env(env)
    sumo = root_env.sumo
    vehicle_ids = list(sumo.vehicle.getIDList())  # type: ignore[attr-defined]

    waiting_times = [
        float(sumo.vehicle.getWaitingTime(veh_id))  # type: ignore[attr-defined]
        for veh_id in vehicle_ids
    ]
    speeds = [
        float(sumo.vehicle.getSpeed(veh_id))  # type: ignore[attr-defined]
        for veh_id in vehicle_ids
    ]

    queue_lengths: list[float] = []
    traffic_signals = getattr(root_env, 'traffic_signals', {})
    for ts in traffic_signals.values():
        for lane_id in ts.lanes:
            queue_lengths.append(float(sumo.lane.getLastStepVehicleNumber(lane_id)))  # type: ignore[attr-defined]

    info0 = infos[0] if infos is not None and len(infos) > 0 else {}
    system_total_waiting_time = info0.get('system_total_waiting_time')
    if system_total_waiting_time is None:
        system_total_waiting_time = float(sum(waiting_times)) if waiting_times else None

    return {
        "waiting_time": float(sum(waiting_times) / len(waiting_times)) if waiting_times else None,
        'queue_length': float(sum(queue_lengths) / len(queue_lengths)) if queue_lengths else None,
        'average_speed': float(sum(speeds) / len(speeds)) if speeds else None,
        "system_total_waiting_time": (
            float(system_total_waiting_time) if system_total_waiting_time is not None else None
        ),
        "congested_vehicle_count": float(
            sum(wait >= congested_waiting_time_threshold for wait in waiting_times)
        ),
    }, dict(zip(vehicle_ids, waiting_times, strict=True))


def summarize_episode_traffic_metrics(series_by_metric: dict[str, list[float]]) -> dict[str, float | int | str]:
    summary: dict[str, float | int | str] = {}
    for metric_name, values in series_by_metric.items():
        if not values:
            continue
        choices = ['cnt', 'avg', 'sum', 'max', 'min']
        kwargs: dict[str, Any] = {}
        if metric_name == 'system_total_waiting_time':
            choices.append('freq_larger_than')
            kwargs['freq_larger_than_args'] = SYSTEM_WAIT_FREQ_ARGS
        summary.update(statistics_dicts(values, metric_name, choices=choices, **kwargs))
    return summary


def average_metric_dicts(rows: list[dict[str, float | int | str]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, int | float)})
    averaged: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if isinstance(row.get(key), int | float)]
        if values:
            averaged[key] = float(np.mean(values))
    return averaged


def numeric_delta_dict(current: dict[str, float], base: dict[str, float]) -> dict[str, float]:
    return {
        key: current[key] - base[key]
        for key in current
        if key in base
    }


def build_primary_metric_table_rows(
    method_name: str,
    rollout_summary: dict[str, Any],
    traffic_summary: dict[str, float],
) -> str:
    return (
        f'| {method_name} | '
        f"{rollout_summary['mean_reward']:.3f} | "
        f"{rollout_summary['mean_steps']:.1f} | "
        f"{rollout_summary['mean_stage_switches']:.2f} | "
        f"{traffic_summary.get('system_total_waiting_time_avg', 0.0):.2f} | "
        f"{traffic_summary.get('system_total_waiting_time_max', 0.0):.2f} |"
    )


def build_secondary_metric_table_rows(method_name: str, traffic_summary: dict[str, float]) -> str:
    return (
        f'| {method_name} | '
        f"{traffic_summary.get('waiting_time_avg', 0.0):.2f} | "
        f"{traffic_summary.get('waiting_time_max', 0.0):.2f} | "
        f"{traffic_summary.get('queue_length_avg', 0.0):.2f} | "
        f"{traffic_summary.get('queue_length_max', 0.0):.2f} | "
        f"{traffic_summary.get('average_speed_avg', 0.0):.2f} | "
        f"{traffic_summary.get('average_speed_min', 0.0):.2f} |"
    )


def build_threshold_metric_table_rows(method_name: str, traffic_summary: dict[str, float]) -> str:
    values = [f"{traffic_summary.get(key, 0.0):.2f}" for key in SUMMARY_THRESHOLD_KEYS]
    return f"| {method_name} | " + ' | '.join(values) + ' |'


def evaluate_method(
    method: str,
    args: argparse.Namespace,
    baseline_cfg: dict[str, Any],
    single_cfg: dict[str, Any],
    double_cfg: dict[str, Any],
    baseline_dir: Path,
    single_dir: Path,
    double_dir: Path,
) -> tuple[list[EpisodeResult], list[dict[str, Any]], dict[str, float]]:
    harl_cfg = build_eval_harl_config(
        args,
        baseline_dir,
        exp_name=f'sumo_{method}_compare',
    )
    runner = create_primary_runner(
        args,
        baseline_cfg['algo_args'],
        harl_cfg['env_args'],
        baseline_dir,
        env_name=harl_cfg['args']['env'],
        exp_name=f'sumo_{method}_compare',
        run_mode='eval',
        eval_threads=1,
    )
    results: list[EpisodeResult] = []
    episode_metric_rows: list[dict[str, Any]] = []

    try:
        policies = init_policies(runner, args, single_cfg, double_cfg, single_dir, double_dir)
        active_env = get_active_env(runner)
        llm_manager = build_llm_manager(active_env) if method == 'llm_stage_switched' else None
        stage_selector = build_stage_selector_with_manager(args, llm_manager) if llm_manager is not None else None
        if stage_selector is not None:
            set_stage_selector(active_env, stage_selector)

        for episode_idx in range(args.episodes):
            obs, _, available_actions = active_env.reset()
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
            set_confirmed_stage(active_env, controller.current_stage)

            episode_reward = 0.0
            stage_switches = 0
            current_stage = 'balanced' if method == 'balanced' else controller.current_stage
            max_problem_nodes = 0
            max_mean_queue = 0.0
            max_mean_density = 0.0
            final_mean_queue = 0.0
            final_mean_density = 0.0
            manual_last_stage = None
            vehicle_peak_waiting_times: dict[str, float] = {}
            peak_congested_vehicle_count = 0
            metric_series = {
                'waiting_time': [],
                'queue_length': [],
                'average_speed': [],
                'system_total_waiting_time': [],
                'congested_vehicle_count': [],
            }

            for step_idx in range(args.max_cycles):
                if method == 'balanced':
                    current_stage = 'balanced'
                elif method == 'stage_switched':
                    current_stage = select_manual_policy_name(step_idx, args)
                    if manual_last_stage is None:
                        manual_last_stage = current_stage
                    elif current_stage != manual_last_stage:
                        stage_switches += 1
                        manual_last_stage = current_stage
                elif method == 'heuristic_stage_switched':
                    if should_fire_heuristic(args, step_idx):
                        decision = select_heuristic_stage(
                            active_env,
                            extract_llm_obses(obs),
                            emergency_queue_threshold=float(args.emergency_queue_threshold),
                        )
                        confirmed_stage, switched = controller.observe(
                            decision.target_stage, step_idx
                        )
                        set_target_stage(active_env, decision.target_stage)
                        set_confirmed_stage(active_env, confirmed_stage)
                        current_stage = confirmed_stage
                        if switched:
                            stage_switches += 1
                        print(
                            f'[Episode {episode_idx + 1}] step={step_idx}: '
                            f'emergency_nodes={list(decision.emergency_nodes)} '
                            f'max_lane_queue={decision.max_lane_queue:.3f} '
                            f'-> confirmed_stage={confirmed_stage}'
                        )
                    else:
                        current_stage = controller.current_stage
                else:
                    assert llm_manager is not None and stage_selector is not None
                    if should_fire_role_llm(args, step_idx):
                        llm_obses = extract_llm_obses(obs)
                        roles = (
                            {}
                            if args.disable_role_llm
                            else llm_manager.execute_llm_all_agents(llm_obses, np.array([]))
                        )
                        selector_output = stage_selector.select_target_stage(
                            roles=roles,
                            current_stage=controller.current_stage,
                            step_idx=step_idx,
                            obses=llm_obses,
                        )
                        confirmed_stage, switched = controller.observe(
                            selector_output.target_stage, step_idx
                        )
                        set_target_stage(active_env, selector_output.target_stage, selector_output)
                        set_confirmed_stage(active_env, confirmed_stage)
                        current_stage = confirmed_stage
                        if switched:
                            stage_switches += 1
                    else:
                        current_stage = controller.current_stage
                obs, available_actions, reward_value, done, infos = step_with_policy_name(
                    runner,
                    policies,
                    runtime,
                    obs,
                    available_actions,
                    current_stage,
                )
                episode_reward += reward_value
                step_metrics, vehicle_waiting_times = collect_compare_step_metrics(
                    active_env,
                    infos,
                    congested_waiting_time_threshold=float(
                        getattr(args, "congested_waiting_time_threshold", 500.0)
                    ),
                )
                for vehicle_id, waiting_time in vehicle_waiting_times.items():
                    vehicle_peak_waiting_times[vehicle_id] = max(
                        vehicle_peak_waiting_times.get(vehicle_id, 0.0), waiting_time
                    )
                peak_congested_vehicle_count = max(
                    peak_congested_vehicle_count,
                    int(step_metrics["congested_vehicle_count"] or 0),
                )
                for metric_name, metric_value in step_metrics.items():
                    if metric_value is not None:
                        metric_series[metric_name].append(metric_value)

                stats = collect_network_stats(active_env)
                final_mean_queue = stats['mean_queue']
                final_mean_density = stats['mean_density']
                max_mean_queue = max(max_mean_queue, final_mean_queue)
                max_mean_density = max(max_mean_density, final_mean_density)
                if method == 'llm_stage_switched' and llm_manager is not None:
                    max_problem_nodes = max(max_problem_nodes, count_problem_nodes(resolve_runtime_env(active_env).cur_roles))
                if done:
                    steps_survived = step_idx + 1
                    break
            else:
                steps_survived = args.max_cycles

            episode_result = EpisodeResult(
                method=method,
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
            results.append(episode_result)

            traffic_stats = summarize_episode_traffic_metrics(metric_series)
            vehicle_waiting_time_threshold = float(
                getattr(args, "vehicle_waiting_time_threshold", 500.0)
            )
            vehicle_low_wait_rate_pct = (
                100.0
                * sum(
                    waiting_time < vehicle_waiting_time_threshold
                    for waiting_time in vehicle_peak_waiting_times.values()
                )
                / len(vehicle_peak_waiting_times)
                if vehicle_peak_waiting_times
                else 0.0
            )
            congestion_success_rate_pct = 100.0 * float(
                peak_congested_vehicle_count
                <= int(getattr(args, "success_max_congested_vehicles", 3))
            )
            episode_metric_rows.append({
                **asdict(episode_result),
                **traffic_stats,
                "peak_congested_vehicle_count": peak_congested_vehicle_count,
                "congestion_success_rate_pct": congestion_success_rate_pct,
                "vehicle_low_wait_rate_pct": vehicle_low_wait_rate_pct,
            })
    finally:
        runner.close()

    traffic_summary = average_metric_dicts(episode_metric_rows)
    return results, episode_metric_rows, traffic_summary


def write_outputs(
    output_dir: Path,
    args: argparse.Namespace,
    baseline_results: list[EpisodeResult],
    stage_results: list[EpisodeResult],
    llm_results: list[EpisodeResult],
    baseline_metric_rows: list[dict[str, Any]],
    stage_metric_rows: list[dict[str, Any]],
    llm_metric_rows: list[dict[str, Any]],
    baseline_traffic_summary: dict[str, float],
    stage_traffic_summary: dict[str, float],
    llm_traffic_summary: dict[str, float],
    baseline_dir: Path,
    single_dir: Path,
    double_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_summary = asdict(summarize('balanced', baseline_results))
    stage_summary = asdict(summarize('stage_switched', stage_results))
    llm_summary = asdict(summarize('llm_stage_switched', llm_results))

    summary = {
        'config': {
            'episodes': args.episodes,
            'seed': args.seed,
            'max_cycles': args.max_cycles,
            'normal_end': args.normal_end,
            'surge_start': args.surge_start,
            'delay_start': args.delay_start,
            'delay_end': args.delay_end,
            'continuous_rate': args.continuous_rate,
            'delay_steps': args.delay_steps,
            'fault_trigger_interval': args.fault_trigger_interval,
            'faulty_ts_candidates': args.faulty_ts_candidates,
            'balanced_checkpoint': str(baseline_dir),
            'redistribution_checkpoint': str(single_dir),
            'stabilization_checkpoint': str(double_dir),
            'llm_model': args.llm_model,
            'llm_base_url': args.llm_base_url,
            'stage_switch_llm_model': args.stage_switch_llm_model or args.llm_model,
            'stage_switch_llm_base_url': args.stage_switch_llm_base_url or args.llm_base_url,
        },
        'methods': {
            'balanced': {
                'rollout': baseline_summary,
                'traffic_metrics': baseline_traffic_summary,
            },
            'stage_switched': {
                'rollout': stage_summary,
                'traffic_metrics': stage_traffic_summary,
            },
            'llm_stage_switched': {
                'rollout': llm_summary,
                'traffic_metrics': llm_traffic_summary,
            },
        },
        'delta': {
            'stage_minus_baseline_rollout': {
                key: stage_summary[key] - baseline_summary[key]
                for key in stage_summary
                if key.startswith('mean_')
            },
            'llm_minus_baseline_rollout': {
                key: llm_summary[key] - baseline_summary[key]
                for key in llm_summary
                if key.startswith('mean_')
            },
            'llm_minus_stage_rollout': {
                key: llm_summary[key] - stage_summary[key]
                for key in llm_summary
                if key.startswith('mean_')
            },
            'stage_minus_baseline_traffic': numeric_delta_dict(stage_traffic_summary, baseline_traffic_summary),
            'llm_minus_baseline_traffic': numeric_delta_dict(llm_traffic_summary, baseline_traffic_summary),
            'llm_minus_stage_traffic': numeric_delta_dict(llm_traffic_summary, stage_traffic_summary),
        },
    }

    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    csv_path = output_dir / 'episode_metrics.csv'
    episode_rows = baseline_metric_rows + stage_metric_rows + llm_metric_rows
    fieldnames = sorted({key for row in episode_rows for key in row.keys()})
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in episode_rows:
            writer.writerow(row)

    md_lines = [
        '# SUMO Stage-Switched Compare',
        '',
        f'- output_dir: `{output_dir}`',
        f'- episodes: `{args.episodes}`',
        f'- windows: normal<`{args.normal_end}` | surge<`{args.delay_start}` | delay<`{args.delay_end}` | surge-recover',
        '',
        '主指标：',
        '| method | mean reward | mean steps | mean stage switches | total_wait_avg | total_wait_max |',
        '|---|---:|---:|---:|---:|---:|',
        build_primary_metric_table_rows('balanced', baseline_summary, baseline_traffic_summary),
        build_primary_metric_table_rows('stage_switched', stage_summary, stage_traffic_summary),
        build_primary_metric_table_rows('llm_stage_switched', llm_summary, llm_traffic_summary),
        '',
        '系统总等待时间阈值步数：',
        '| method | >500 | >1000 | >2000 | >3000 | >4000 | >5000 | >6000 | >7000 | >8000 | >9000 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        build_threshold_metric_table_rows('balanced', baseline_traffic_summary),
        build_threshold_metric_table_rows('stage_switched', stage_traffic_summary),
        build_threshold_metric_table_rows('llm_stage_switched', llm_traffic_summary),
        '',
        '补充交通指标：',
        '| method | waiting_avg | waiting_max | queue_avg | queue_max | speed_avg | speed_min |',
        '|---|---:|---:|---:|---:|---:|---:|',
        build_secondary_metric_table_rows('balanced', baseline_traffic_summary),
        build_secondary_metric_table_rows('stage_switched', stage_traffic_summary),
        build_secondary_metric_table_rows('llm_stage_switched', llm_traffic_summary),
        '',
        '说明：',
        '- `mean_stage_switches` 是平均每个 episode 真实发生的策略切换次数。',
        '- `>500` 到 `>9000` 表示每个 episode 内，系统总等待时间大于等于该阈值的 step 数，再对 episodes 取平均。',
    ]
    (output_dir / 'summary.md').write_text('\n'.join(md_lines), encoding='utf-8')


def main() -> None:
    args = parse_args()
    baseline_dir = resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = resolve_optional_checkpoint(args.redistribution_checkpoint, REDISTRIBUTION_STAGE_CHECKPOINT)
    double_dir = resolve_optional_checkpoint(args.stabilization_checkpoint, STABILIZATION_STAGE_CHECKPOINT)
    baseline_cfg = load_checkpoint_config(baseline_dir)
    single_cfg = load_checkpoint_config(single_dir)
    double_cfg = load_checkpoint_config(double_dir)
    output_dir = resolve_output_dir(args.output_dir, 'compare')

    setup_llm_env(args.llm_model, args.llm_base_url)
    os.environ.setdefault('STAGE_SWITCH_LLM_LOG_PATH', str(output_dir / 'stage_switch_llm.jsonl'))
    os.environ.setdefault('LLM_TRACE_DIR', str(output_dir / 'llm_traces'))

    baseline_results, baseline_metric_rows, baseline_traffic_summary = evaluate_method(
        'balanced',
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
    )
    stage_results, stage_metric_rows, stage_traffic_summary = evaluate_method(
        'stage_switched',
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
    )
    llm_results, llm_metric_rows, llm_traffic_summary = evaluate_method(
        'llm_stage_switched',
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
    )
    write_outputs(
        output_dir,
        args,
        baseline_results,
        stage_results,
        llm_results,
        baseline_metric_rows,
        stage_metric_rows,
        llm_metric_rows,
        baseline_traffic_summary,
        stage_traffic_summary,
        llm_traffic_summary,
        baseline_dir,
        single_dir,
        double_dir,
    )

    print(f'compare outputs: {output_dir}')
    print(f'  - {output_dir / "summary.json"}')
    print(f'  - {output_dir / "episode_metrics.csv"}')
    print(f'  - {output_dir / "summary.md"}')


if __name__ == '__main__':
    main()
