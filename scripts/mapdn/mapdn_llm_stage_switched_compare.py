#!/usr/bin/env python
"""MAPDN 三组 compare：balanced / 人工切换 / LLM 切换。"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

_rollout = cast(Any, importlib.import_module('scripts.mapdn.mapdn_llm_stage_switched_rollout'))

BALANCED_CHECKPOINT = _rollout.BALANCED_CHECKPOINT
DEFAULT_LLM_BASE_URL = _rollout.DEFAULT_LLM_BASE_URL
DEFAULT_LLM_MODEL = _rollout.DEFAULT_LLM_MODEL
DEFAULT_LLM_FIRE_STEPS = _rollout.DEFAULT_LLM_FIRE_STEPS
DEFAULT_MAX_CYCLES = _rollout.DEFAULT_MAX_CYCLES
STABILIZATION_STAGE_CHECKPOINT = _rollout.STABILIZATION_STAGE_CHECKPOINT
REDISTRIBUTION_STAGE_CHECKPOINT = _rollout.REDISTRIBUTION_STAGE_CHECKPOINT
STAGE_WINDOWS = _rollout.STAGE_WINDOWS
StageController = _rollout.StageController
build_llm_manager = _rollout.build_llm_manager
build_primary_runner = _rollout.build_primary_runner
build_stage_prompt_context = _rollout.build_stage_prompt_context
build_stage_selector_with_manager = _rollout.build_stage_selector_with_manager
extract_llm_obses = _rollout.extract_llm_obses
get_eval_envs = _rollout.get_eval_envs
get_stage_window = _rollout.get_stage_window
init_policies = _rollout.init_policies
load_checkpoint_config = _rollout.load_checkpoint_config
parse_fire_steps = _rollout.parse_fire_steps
resolve_checkpoint_dir = _rollout.resolve_checkpoint_dir
run_policy_step = _rollout.run_policy_step
setup_llm_env = _rollout.setup_llm_env
step_env = _rollout.step_env
write_llm_trace = _rollout.write_llm_trace
resolve_runtime_env = _rollout.resolve_runtime_env

DEFAULT_OUTPUT_BASE = REPO_ROOT / 'outputs-2609/mapdn_llm_stage_compare'
VOLTAGE_LOWER_BOUND = 0.95
VOLTAGE_UPPER_BOUND = 1.05


@dataclass
class EpisodeResult:
    method: str
    episode_idx: int
    seed: int
    steps_survived: int
    episode_reward: float
    stage_switches: int
    final_stage: str
    llm_calls: int


@dataclass
class MethodSummary:
    method: str
    episodes: int
    mean_reward: float
    mean_steps: float
    mean_stage_switches: float
    mean_llm_calls: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='MAPDN 三组 compare')
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--algo', default='mappo')
    parser.add_argument('--balanced-checkpoint', type=Path, default=BALANCED_CHECKPOINT)
    parser.add_argument('--redistribution-checkpoint', type=Path, default=REDISTRIBUTION_STAGE_CHECKPOINT)
    parser.add_argument('--stabilization-checkpoint', type=Path, default=STABILIZATION_STAGE_CHECKPOINT)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--llm-model', default=DEFAULT_LLM_MODEL)
    parser.add_argument('--llm-base-url', default=DEFAULT_LLM_BASE_URL)
    parser.add_argument('--stage-switch-llm-model', default=None)
    parser.add_argument('--stage-switch-llm-base-url', default=None)
    parser.add_argument('--llm-fire-steps', default=DEFAULT_LLM_FIRE_STEPS)
    parser.add_argument('--disable-role-llm', action='store_true', help='关闭角色 LLM；阶段 LLM 将收到角色未知提示')
    parser.add_argument('--disable-stage-switch-llm', action='store_true', help='关闭阶段 LLM；按问题节点数规则切换')
    parser.add_argument('--initial-stage', choices=['balanced', 'redistribution', 'stabilization'], default='balanced')
    parser.add_argument('--min-stage-hold-steps', type=int, default=0)
    parser.add_argument('--max-cycles', type=int, default=DEFAULT_MAX_CYCLES)
    return parser.parse_args()


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return DEFAULT_OUTPUT_BASE / stamp


def unwrap_info_dict(infos: Any) -> dict[str, Any]:
    current = infos
    while isinstance(current, list | tuple | np.ndarray):
        if len(current) == 0:
            return {}
        current = current[0]
    if isinstance(current, dict):
        return current
    return {}


def collect_compare_step_metrics(infos: Any) -> dict[str, float | None]:
    info = unwrap_info_dict(infos)
    return {
        'average_voltage_deviation': to_optional_float(info.get('average_voltage_deviation')),
        'average_voltage': to_optional_float(info.get('average_voltage')),
        'totally_controllable_ratio': to_optional_float(info.get('totally_controllable_ratio')),
        'total_line_loss': to_optional_float(info.get('total_line_loss')),
        'q_loss': to_optional_float(info.get('q_loss')),
    }


def to_optional_float(value: Any) -> float | None:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return float(arr.reshape(-1)[0])


def build_sgen_bus_mapping(runtime_env: Any) -> tuple[Any, dict[int, int]]:
    env = resolve_runtime_env(runtime_env)
    root_env = getattr(env, 'root_env', None)
    if root_env is None:
        raise RuntimeError(f'当前环境缺少 root_env，无法提取 sgen 电压: {type(env).__name__}')
    powergrid = getattr(root_env, 'powergrid', None)
    if powergrid is None:
        raise RuntimeError('当前 root_env 缺少 powergrid，无法提取 sgen 电压')
    mapping = {
        int(sgen_idx): int(powergrid.sgen.at[sgen_idx, 'bus'])
        for sgen_idx in powergrid.sgen.index
    }
    return root_env, mapping


def violation_severity(vm_pu: float, v_lower: float, v_upper: float) -> float:
    return max(0.0, v_lower - vm_pu, vm_pu - v_upper)


def collect_sgen_voltage_rows(
    root_env: Any,
    *,
    method: str,
    episode_idx: int,
    step_idx: int,
    sgen_to_bus: dict[int, int],
    v_lower: float = VOLTAGE_LOWER_BOUND,
    v_upper: float = VOLTAGE_UPPER_BOUND,
) -> list[dict[str, Any]]:
    powergrid = root_env.powergrid
    vm_pu = powergrid.res_bus['vm_pu']
    rows: list[dict[str, Any]] = []
    for sgen_idx, host_bus in sgen_to_bus.items():
        local_vm_pu = float(vm_pu.loc[host_bus])
        local_violation = not (v_lower <= local_vm_pu <= v_upper)
        rows.append({
            'method': method,
            'episode_idx': episode_idx,
            'step': step_idx,
            'sgen_idx': sgen_idx,
            'host_bus_id': host_bus,
            'local_vm_pu': local_vm_pu,
            'local_violation': int(local_violation),
            'local_violation_severity': violation_severity(local_vm_pu, v_lower, v_upper),
        })
    return rows


def collect_voltage_coverage_flags(
    root_env: Any,
    sgen_to_bus: dict[int, int],
    *,
    v_lower: float = VOLTAGE_LOWER_BOUND,
    v_upper: float = VOLTAGE_UPPER_BOUND,
    preferred_lower: float = 0.96,
    preferred_upper: float = 1.04,
) -> dict[str, int]:
    """Return per-step all-node voltage coverage flags."""
    vm_pu = root_env.powergrid.res_bus["vm_pu"]
    all_bus_values = [float(value) for value in vm_pu.tolist()]
    sgen_values = [float(vm_pu.loc[bus_id]) for bus_id in sgen_to_bus.values()]
    return {
        "sgen_safe": int(all(v_lower <= value <= v_upper for value in sgen_values)),
        "all_bus_safe": int(all(v_lower <= value <= v_upper for value in all_bus_values)),
        "sgen_preferred": int(all(preferred_lower <= value <= preferred_upper for value in sgen_values)),
    }


def summarize_episode_sgen_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            str(row['method']),
            int(row['episode_idx']),
            int(row['sgen_idx']),
            int(row['host_bus_id']),
        )
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for key, group_rows in sorted(grouped.items()):
        method, episode_idx, sgen_idx, host_bus_id = key
        vm_values = [float(item['local_vm_pu']) for item in group_rows]
        violation_values = [int(item['local_violation']) for item in group_rows]
        severity_values = [float(item['local_violation_severity']) for item in group_rows]
        n_steps = len(group_rows)
        n_violations = int(sum(violation_values))
        summary_rows.append({
            'method': method,
            'episode_idx': episode_idx,
            'sgen_idx': sgen_idx,
            'host_bus_id': host_bus_id,
            'n_steps': n_steps,
            'min_vm_pu': float(min(vm_values)),
            'max_vm_pu': float(max(vm_values)),
            'mean_vm_pu': float(np.mean(vm_values)),
            'n_violations': n_violations,
            'violation_ratio': float(n_violations / n_steps) if n_steps else 0.0,
            'max_violation_severity': float(max(severity_values)) if severity_values else 0.0,
        })
    return summary_rows


def summarize_numeric_series(series_by_metric: dict[str, list[float]]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for metric_name, values in series_by_metric.items():
        if not values:
            continue
        summary[f'{metric_name}_avg'] = float(np.mean(values))
        summary[f'{metric_name}_max'] = float(np.max(values))
        summary[f'{metric_name}_min'] = float(np.min(values))
    return summary


def average_metric_dicts(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, int | float)})
    averaged: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if isinstance(row.get(key), int | float)]
        if values:
            averaged[key] = float(np.mean(values))
    return averaged


def summarize(method: str, results: list[EpisodeResult]) -> MethodSummary:
    if not results:
        return MethodSummary(
            method=method,
            episodes=0,
            mean_reward=0.0,
            mean_steps=0.0,
            mean_stage_switches=0.0,
            mean_llm_calls=0.0,
        )
    return MethodSummary(
        method=method,
        episodes=len(results),
        mean_reward=float(np.mean([item.episode_reward for item in results])),
        mean_steps=float(np.mean([item.steps_survived for item in results])),
        mean_stage_switches=float(np.mean([item.stage_switches for item in results])),
        mean_llm_calls=float(np.mean([item.llm_calls for item in results])),
    )


def numeric_delta_dict(current: dict[str, float], base: dict[str, float]) -> dict[str, float]:
    return {
        key: current[key] - base[key]
        for key in current
        if key in base
    }


def select_manual_policy_name(step_idx: int, max_cycles: int) -> str:
    return get_stage_window(step_idx, max_cycles).stage_name


def evaluate_method(
    method: str,
    args: argparse.Namespace,
    fire_steps: list[int],
    baseline_cfg: dict[str, Any],
    single_cfg: dict[str, Any],
    double_cfg: dict[str, Any],
    baseline_dir: Path,
    single_dir: Path,
    double_dir: Path,
    output_dir: Path,
) -> tuple[list[EpisodeResult], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    runner = build_primary_runner(args, baseline_dir, output_dir)
    eval_envs = get_eval_envs(runner)
    llm_manager = None
    llm_parent = None
    stage_selector = None
    llm_trace_dir = output_dir / 'llm_traces' / method
    results: list[EpisodeResult] = []
    episode_metric_rows: list[dict[str, Any]] = []
    sgen_series_rows: list[dict[str, Any]] = []
    sgen_summary_rows: list[dict[str, Any]] = []
    root_env, sgen_to_bus = build_sgen_bus_mapping(eval_envs)

    try:
        if method == 'llm_stage_switched':
            llm_manager, llm_parent = build_llm_manager(eval_envs)
            stage_selector = build_stage_selector_with_manager(args, llm_manager)
            llm_parent.set_stage_selector(stage_selector)

        policies = init_policies(
            args,
            runner,
            baseline_cfg,
            single_cfg,
            double_cfg,
            baseline_dir,
            single_dir,
            double_dir,
        )

        for episode_idx in range(args.episodes):
            obs, _, available_actions = eval_envs.reset()
            runtimes = {
                name: bundle.reset_runtime(int(obs.shape[0]), runner.num_agents)
                for name, bundle in policies.items()
            }
            controller = StageController(
                current_stage=args.initial_stage,
                min_hold_steps=max(args.min_stage_hold_steps, 0),
            )
            episode_reward = 0.0
            stage_switches = 0
            llm_calls = 0
            steps_survived = 0
            current_stage = 'balanced'
            manual_last_stage = None
            metric_series = {
                'average_voltage_deviation': [],
                'average_voltage': [],
                'totally_controllable_ratio': [],
                'total_line_loss': [],
                'q_loss': [],
            }
            episode_sgen_rows: list[dict[str, Any]] = []
            coverage_counts = {"sgen_safe": 0, "all_bus_safe": 0, "sgen_preferred": 0}
            voltage_history: list[dict[str, float]] = []

            if llm_parent is not None:
                llm_parent.cur_roles = {}
                llm_parent.set_confirmed_stage(controller.current_stage)
                llm_parent.set_target_stage(controller.current_stage)

            for _ in range(args.max_cycles):
                step_idx = llm_parent.cur_step if llm_parent is not None else steps_survived

                if method == 'balanced':
                    current_stage = 'balanced'
                elif method == 'stage_switched':
                    current_stage = select_manual_policy_name(step_idx, args.max_cycles)
                    if manual_last_stage is None:
                        manual_last_stage = current_stage
                    elif current_stage != manual_last_stage:
                        stage_switches += 1
                        manual_last_stage = current_stage
                elif method == 'llm_stage_switched':
                    assert llm_manager is not None
                    assert llm_parent is not None
                    assert stage_selector is not None
                    context = {
                        **build_stage_prompt_context(step_idx, args.max_cycles),
                        **_rollout.summarize_global_voltage_history(voltage_history),
                    }
                    llm_parent.set_stage_prompt_context(context)
                    if step_idx in fire_steps:
                        llm_obses = extract_llm_obses(obs)
                        roles = {} if args.disable_role_llm else llm_manager.execute_llm_all_agents(llm_obses, np.array([]))
                        llm_calls += int(not args.disable_role_llm) + int(stage_selector.mode == "llm")
                        selector_output = stage_selector.select_target_stage(
                            roles=roles,
                            current_stage=controller.current_stage,
                            step_idx=step_idx,
                            obses=llm_obses,
                        )
                        confirmed_stage, switched = controller.observe(
                            selector_output.target_stage,
                            step_idx,
                        )
                        llm_parent.set_target_stage(selector_output.target_stage, selector_output)
                        llm_parent.set_confirmed_stage(confirmed_stage)
                        write_llm_trace(
                            llm_trace_dir,
                            episode_idx=episode_idx,
                            step_idx=step_idx,
                            llm_manager=llm_manager,
                            selector_output=selector_output,
                            confirmed_stage=confirmed_stage,
                            switched=switched,
                            context=context,
                        )
                        if switched:
                            stage_switches += 1
                    current_stage = controller.current_stage
                else:
                    raise RuntimeError(f'未知 method: {method}')

                actions = run_policy_step(
                    policies[current_stage],
                    runtimes[current_stage],
                    obs,
                    available_actions,
                )
                obs, available_actions, reward_value, done, infos = step_env(eval_envs, actions)
                _rollout.update_global_voltage_history(voltage_history, eval_envs)
                episode_reward += reward_value
                steps_survived += 1

                step_metrics = collect_compare_step_metrics(infos)
                for metric_name, metric_value in step_metrics.items():
                    if metric_value is not None:
                        metric_series[metric_name].append(metric_value)

                step_sgen_rows = collect_sgen_voltage_rows(
                    root_env,
                    method=method,
                    episode_idx=episode_idx,
                    step_idx=step_idx,
                    sgen_to_bus=sgen_to_bus,
                )
                episode_sgen_rows.extend(step_sgen_rows)
                sgen_series_rows.extend(step_sgen_rows)
                for name, flag in collect_voltage_coverage_flags(root_env, sgen_to_bus).items():
                    coverage_counts[name] += flag

                if done:
                    break

            result = EpisodeResult(
                method=method,
                episode_idx=episode_idx,
                seed=args.seed,
                steps_survived=steps_survived,
                episode_reward=episode_reward,
                stage_switches=stage_switches,
                final_stage=current_stage,
                llm_calls=llm_calls,
            )
            results.append(result)
            episode_sgen_summary = summarize_episode_sgen_rows(episode_sgen_rows)
            sgen_summary_rows.extend(episode_sgen_summary)
            total_sgen_voltage_violations = int(
                sum(int(row['n_violations']) for row in episode_sgen_summary)
            )
            violating_sgen_count = int(
                sum(1 for row in episode_sgen_summary if int(row['n_violations']) > 0)
            )
            episode_metric_rows.append({
                **asdict(result),
                **summarize_numeric_series(metric_series),
                'sgen_total_voltage_violations': total_sgen_voltage_violations,
                "sgen_violating_count": violating_sgen_count,
                "sgen_safe_coverage_pct": 100.0 * coverage_counts["sgen_safe"] / args.max_cycles if args.max_cycles else 0.0,
                "all_bus_safe_coverage_pct": 100.0 * coverage_counts["all_bus_safe"] / args.max_cycles if args.max_cycles else 0.0,
                "sgen_preferred_coverage_pct": 100.0 * coverage_counts["sgen_preferred"] / args.max_cycles if args.max_cycles else 0.0,
                "lm60_pct": 100.0 if coverage_counts["all_bus_safe"] >= 0.60 * args.max_cycles else 0.0,
                "lm65_pct": 100.0 if coverage_counts["all_bus_safe"] >= 0.65 * args.max_cycles else 0.0,
                "lm70_pct": 100.0 if coverage_counts["all_bus_safe"] >= 0.70 * args.max_cycles else 0.0,
            })
    finally:
        if hasattr(eval_envs, 'close'):
            eval_envs.close()
        runner.close()

    return results, episode_metric_rows, sgen_summary_rows, sgen_series_rows


def build_primary_table_row(
    method_name: str,
    rollout_summary: dict[str, Any],
    metric_summary: dict[str, float],
) -> str:
    return (
        f'| {method_name} | '
        f"{rollout_summary['mean_reward']:.3f} | "
        f"{rollout_summary['mean_steps']:.1f} | "
        f"{rollout_summary['mean_stage_switches']:.2f} | "
        f"{rollout_summary['mean_llm_calls']:.2f} | "
        f"{metric_summary.get('sgen_total_voltage_violations', 0.0):.2f} | "
        f"{metric_summary.get('sgen_violating_count', 0.0):.2f} | "
        f"{metric_summary.get('average_voltage_deviation_avg', 0.0):.6f} | "
        f"{metric_summary.get('average_voltage_avg', 0.0):.6f} |"
    )


def build_secondary_table_row(method_name: str, metric_summary: dict[str, float]) -> str:
    return (
        f'| {method_name} | '
        f"{metric_summary.get('total_line_loss_avg', 0.0):.6f} | "
        f"{metric_summary.get('total_line_loss_max', 0.0):.6f} | "
        f"{metric_summary.get('q_loss_avg', 0.0):.6f} | "
        f"{metric_summary.get('q_loss_max', 0.0):.6f} | "
        f"{metric_summary.get('average_voltage_min', 0.0):.6f} | "
        f"{metric_summary.get('average_voltage_deviation_max', 0.0):.6f} |"
    )


def build_coverage_table_row(method_name: str, metric_summary: dict[str, float]) -> str:
    return (
        f"| {method_name} | "
        f"{metric_summary.get('sgen_safe_coverage_pct', 0.0):.2f}% | "
        f"{metric_summary.get('all_bus_safe_coverage_pct', 0.0):.2f}% | "
        f"{metric_summary.get('sgen_preferred_coverage_pct', 0.0):.2f}% |"
    )


def build_lm_table_row(method_name: str, metric_summary: dict[str, float]) -> str:
    return (
        f"| {method_name} | {metric_summary.get('lm60_pct', 0.0):.2f}% | "
        f"{metric_summary.get('lm65_pct', 0.0):.2f}% | "
        f"{metric_summary.get('lm70_pct', 0.0):.2f}% |"
    )


def write_outputs(
    output_dir: Path,
    args: argparse.Namespace,
    fire_steps: list[int],
    baseline_results: list[EpisodeResult],
    stage_results: list[EpisodeResult],
    llm_results: list[EpisodeResult],
    baseline_metric_rows: list[dict[str, Any]],
    stage_metric_rows: list[dict[str, Any]],
    llm_metric_rows: list[dict[str, Any]],
    baseline_sgen_summary_rows: list[dict[str, Any]],
    stage_sgen_summary_rows: list[dict[str, Any]],
    llm_sgen_summary_rows: list[dict[str, Any]],
    baseline_sgen_series_rows: list[dict[str, Any]],
    stage_sgen_series_rows: list[dict[str, Any]],
    llm_sgen_series_rows: list[dict[str, Any]],
    baseline_dir: Path,
    single_dir: Path,
    double_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_summary = asdict(summarize('balanced', baseline_results))
    stage_summary = asdict(summarize('stage_switched', stage_results))
    llm_summary = asdict(summarize('llm_stage_switched', llm_results))

    baseline_metric_summary = average_metric_dicts(baseline_metric_rows)
    stage_metric_summary = average_metric_dicts(stage_metric_rows)
    llm_metric_summary = average_metric_dicts(llm_metric_rows)

    summary = {
        'config': {
            'date': '2026-07-19',
            'episodes': args.episodes,
            'seed': args.seed,
            'max_cycles': args.max_cycles,
            'llm_fire_steps': fire_steps,
            'initial_stage': args.initial_stage,
            'min_stage_hold_steps': args.min_stage_hold_steps,
            'balanced_checkpoint': str(baseline_dir),
            'redistribution_checkpoint': str(single_dir),
            'stabilization_checkpoint': str(double_dir),
            'llm_model': args.llm_model,
            'llm_base_url': args.llm_base_url,
            'stage_switch_llm_model': args.stage_switch_llm_model or args.llm_model,
            'stage_switch_llm_base_url': args.stage_switch_llm_base_url or args.llm_base_url,
            'stage_windows': [
                {
                    'stage_name': spec.stage_name,
                    'start_step': spec.start_step,
                    'end_step': spec.end_step,
                    'case_label': spec.case_label,
                }
                for spec in STAGE_WINDOWS
            ],
        },
        'methods': {
            'balanced': {
                'rollout': baseline_summary,
                'mapdn_metrics': baseline_metric_summary,
            },
            'stage_switched': {
                'rollout': stage_summary,
                'mapdn_metrics': stage_metric_summary,
            },
            'llm_stage_switched': {
                'rollout': llm_summary,
                'mapdn_metrics': llm_metric_summary,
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
            'stage_minus_baseline_mapdn': numeric_delta_dict(stage_metric_summary, baseline_metric_summary),
            'llm_minus_baseline_mapdn': numeric_delta_dict(llm_metric_summary, baseline_metric_summary),
            'llm_minus_stage_mapdn': numeric_delta_dict(llm_metric_summary, stage_metric_summary),
        },
    }
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )

    episode_rows = baseline_metric_rows + stage_metric_rows + llm_metric_rows
    sgen_summary_all_rows = baseline_sgen_summary_rows + stage_sgen_summary_rows + llm_sgen_summary_rows
    sgen_series_all_rows = baseline_sgen_series_rows + stage_sgen_series_rows + llm_sgen_series_rows
    csv_path = output_dir / 'episode_metrics.csv'
    fieldnames = sorted({key for row in episode_rows for key in row.keys() if key not in {"lm60_pct", "lm65_pct", "lm70_pct"}})
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in episode_rows:
            writer.writerow({key: value for key, value in row.items() if key not in {"lm60_pct", "lm65_pct", "lm70_pct"}})

    sgen_summary_path = output_dir / 'episode_sgen_voltage_summary.csv'
    if sgen_summary_all_rows:
        sgen_summary_fields = sorted({key for row in sgen_summary_all_rows for key in row.keys()})
        with sgen_summary_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=sgen_summary_fields)
            writer.writeheader()
            for row in sgen_summary_all_rows:
                writer.writerow(row)

    sgen_series_path = output_dir / 'episode_sgen_voltage_series.csv'
    if sgen_series_all_rows:
        sgen_series_fields = sorted({key for row in sgen_series_all_rows for key in row.keys()})
        with sgen_series_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=sgen_series_fields)
            writer.writeheader()
            for row in sgen_series_all_rows:
                writer.writerow(row)

    md_lines = [
        '# MAPDN Stage-Switched Compare',
        '',
        f'- output_dir: `{output_dir}`',
        f'- episodes: `{args.episodes}`',
        '- case33 windows: balanced=`[0,40)` | redistribution=`[40,140)` | stabilization=`[140,240)`',
        f'- llm_fire_steps: `{fire_steps}`',
        '',
        '主指标：',
        '| method | mean reward | mean steps | mean stage switches | mean llm calls | sgen_viol_total_avg | sgen_violating_count_avg | voltage_dev_avg | average_voltage_avg |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
        build_primary_table_row('balanced', baseline_summary, baseline_metric_summary),
        build_primary_table_row('stage_switched', stage_summary, stage_metric_summary),
        build_primary_table_row('llm_stage_switched', llm_summary, llm_metric_summary),
        '',
        "Episode success rate (all-bus safe coverage threshold):",
        "| method | LM60 | LM65 | LM70 |",
        "|---|---:|---:|---:|",
        build_lm_table_row("balanced", baseline_metric_summary),
        build_lm_table_row("stage_switched", stage_metric_summary),
        build_lm_table_row("llm_stage_switched", llm_metric_summary),
        "",
        "Voltage coverage (mean of per-episode step percentages):",
        "| method | sgen safe [0.95,1.05] | all-bus safe [0.95,1.05] | sgen preferred [0.96,1.04] |",
        "|---|---:|---:|---:|",
        build_coverage_table_row("balanced", baseline_metric_summary),
        build_coverage_table_row("stage_switched", stage_metric_summary),
        build_coverage_table_row("llm_stage_switched", llm_metric_summary),
        "",
        '补充 MAPDN 指标：',
        '| method | line_loss_avg | line_loss_max | q_loss_avg | q_loss_max | average_voltage_min | voltage_dev_max |',
        '|---|---:|---:|---:|---:|---:|---:|',
        build_secondary_table_row('balanced', baseline_metric_summary),
        build_secondary_table_row('stage_switched', stage_metric_summary),
        build_secondary_table_row('llm_stage_switched', llm_metric_summary),
        '',
        '说明：',
        '- `balanced` 全程只用 balanced checkpoint，不切策略。',
        '- `stage_switched` 在真实工况窗口边界同步切到对应 checkpoint。',
        '- `llm_stage_switched` 复用现有 role LLM + stage LLM 决策链路。',
        '- `sgen_viol_total_avg` 是每个 episode 内，所有 sgen 的越界次数总和，再对 episodes 取平均。',
        '- 逐回合、逐 sgen 明细见 `episode_sgen_voltage_summary.csv`；逐步时序见 `episode_sgen_voltage_series.csv`。',
    ]
    (output_dir / 'summary.md').write_text('\n'.join(md_lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    if args.max_cycles != DEFAULT_MAX_CYCLES:
        print(
            f'[warn] 当前 case33 compare 默认按 240 步设计；你传入了 max_cycles={args.max_cycles}。'
        )

    setup_llm_env(args.llm_model, args.llm_base_url)
    fire_steps = parse_fire_steps(args.llm_fire_steps)
    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ['STAGE_SWITCH_LLM_LOG_PATH'] = str(output_dir / 'stage_switch_llm.jsonl')

    baseline_dir = resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = resolve_checkpoint_dir(args.stabilization_checkpoint)
    baseline_cfg = load_checkpoint_config(baseline_dir)
    single_cfg = load_checkpoint_config(single_dir)
    double_cfg = load_checkpoint_config(double_dir)

    baseline_results, baseline_metric_rows, baseline_sgen_summary_rows, baseline_sgen_series_rows = evaluate_method(
        'balanced',
        args,
        fire_steps,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
        output_dir,
    )
    stage_results, stage_metric_rows, stage_sgen_summary_rows, stage_sgen_series_rows = evaluate_method(
        'stage_switched',
        args,
        fire_steps,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
        output_dir,
    )
    llm_results, llm_metric_rows, llm_sgen_summary_rows, llm_sgen_series_rows = evaluate_method(
        'llm_stage_switched',
        args,
        fire_steps,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
        output_dir,
    )

    write_outputs(
        output_dir,
        args,
        fire_steps,
        baseline_results,
        stage_results,
        llm_results,
        baseline_metric_rows,
        stage_metric_rows,
        llm_metric_rows,
        baseline_sgen_summary_rows,
        stage_sgen_summary_rows,
        llm_sgen_summary_rows,
        baseline_sgen_series_rows,
        stage_sgen_series_rows,
        llm_sgen_series_rows,
        baseline_dir,
        single_dir,
        double_dir,
    )

    print(f'compare outputs: {output_dir}')
    print(f'  - {output_dir / "summary.json"}')
    print(f'  - {output_dir / "episode_metrics.csv"}')
    print(f'  - {output_dir / "summary.md"}')
    print(f'  - {output_dir / "episode_sgen_voltage_summary.csv"}')
    print(f'  - {output_dir / "episode_sgen_voltage_series.csv"}')


if __name__ == '__main__':
    main()
