#!/usr/bin/env python
"""MAPDN case33 的纯规则策略切换基线。

本脚本不调用角色 LLM 或策略切换 LLM。它复用既有 MAPDN compare 的环境、
checkpoint、策略执行与指标采集逻辑，仅以实时 ``res_bus.vm_pu`` 决定应使用的
三套 MAPPO 策略：无越限用 balanced，1 个越限节点用 redistribution，多个用 stabilization。
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast



REPO_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

_compare = cast(Any, importlib.import_module("scripts.mapdn.mapdn_llm_stage_switched_compare"))
_rollout = cast(Any, importlib.import_module("scripts.mapdn.mapdn_llm_stage_switched_rollout"))


@dataclass(frozen=True)
class HeuristicStageDecision:
    """一次由全网母线电压作出的、可落盘的规则决策。"""

    target_stage: str
    deviating_bus_ids: tuple[int, ...]
    max_abs_voltage_deviation: float


def select_heuristic_stage(
    root_env: Any,
    *,
    voltage_deviation_threshold: float = 0.05,
) -> HeuristicStageDecision:
    """按 ``abs(vm_pu - 1.0) > threshold`` 的母线数选择 MAPPO 策略。

    阈值使用严格大于，与既有比较指标中 ``[0.95, 1.05]`` 为安全区间的
    口径一致。因此恰好等于 0.95 或 1.05 pu 不视为越限。
    """

    if voltage_deviation_threshold < 0:
        raise ValueError("voltage_deviation_threshold 不能为负数")
    powergrid = getattr(root_env, "powergrid", None)
    res_bus = getattr(powergrid, "res_bus", None)
    if res_bus is None or "vm_pu" not in res_bus:
        raise RuntimeError("MAPDN root_env 缺少 powergrid.res_bus.vm_pu，无法进行规则切换")

    deviating_bus_ids: list[int] = []
    max_abs_voltage_deviation = 0.0
    for bus_id, vm_pu in res_bus["vm_pu"].items():
        deviation = abs(float(vm_pu) - 1.0)
        max_abs_voltage_deviation = max(max_abs_voltage_deviation, deviation)
        if deviation > voltage_deviation_threshold:
            deviating_bus_ids.append(int(bus_id))

    if len(deviating_bus_ids) > 1:
        target_stage = "stabilization"
    elif deviating_bus_ids:
        target_stage = "redistribution"
    else:
        target_stage = "balanced"
    return HeuristicStageDecision(
        target_stage=target_stage,
        deviating_bus_ids=tuple(deviating_bus_ids),
        max_abs_voltage_deviation=max_abs_voltage_deviation,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MAPDN case33 纯规则 stage-switch compare")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--algo", default="mappo")
    parser.add_argument("--balanced-checkpoint", type=Path, default=_rollout.BALANCED_CHECKPOINT)
    parser.add_argument("--redistribution-checkpoint", type=Path, default=_rollout.REDISTRIBUTION_STAGE_CHECKPOINT)
    parser.add_argument("--stabilization-checkpoint", type=Path, default=_rollout.STABILIZATION_STAGE_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--initial-stage", choices=["balanced", "redistribution", "stabilization"], default="balanced")
    parser.add_argument("--min-stage-hold-steps", type=int, default=0)
    parser.add_argument("--max-cycles", type=int, default=_rollout.DEFAULT_MAX_CYCLES)
    parser.add_argument("--redistribution-load-add-min", type=float, default=_rollout.COMBINED_SINGLE_STAGE_LOAD_ADD_MIN)
    parser.add_argument("--redistribution-load-add-max", type=float, default=_rollout.COMBINED_SINGLE_STAGE_LOAD_ADD_MAX)
    parser.add_argument("--stabilization-load-add-min", type=float, default=_rollout.COMBINED_DOUBLE_STAGE_LOAD_ADD_MIN)
    parser.add_argument("--stabilization-load-add-max", type=float, default=_rollout.COMBINED_DOUBLE_STAGE_LOAD_ADD_MAX)
    parser.add_argument("--stabilization-action-reduction", type=float, default=_rollout.COMBINED_DOUBLE_ACTION_REDUCTION)
    parser.add_argument("--voltage-deviation-threshold", type=float, default=0.05)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_heuristic_method(
    args: argparse.Namespace,
    output_dir: Path,
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """评测纯规则基线，并返回与批量 compare runner 兼容的结果。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir = _rollout.resolve_checkpoint_dir(args.balanced_checkpoint)
    single_dir = _rollout.resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = _rollout.resolve_checkpoint_dir(args.stabilization_checkpoint)
    baseline_cfg = _rollout.load_checkpoint_config(baseline_dir)
    single_cfg = _rollout.load_checkpoint_config(single_dir)
    double_cfg = _rollout.load_checkpoint_config(double_dir)

    runner = _rollout.build_primary_runner(args, baseline_dir, output_dir)
    eval_envs = _rollout.get_eval_envs(runner)
    root_env, sgen_to_bus = _compare.build_sgen_bus_mapping(eval_envs)
    results: list[Any] = []
    metric_rows: list[dict[str, Any]] = []
    sgen_summary_rows: list[dict[str, Any]] = []
    sgen_series_rows: list[dict[str, Any]] = []
    decision_rows: list[dict[str, Any]] = []

    try:
        policies = _rollout.init_policies(
            args, runner, baseline_cfg, single_cfg, double_cfg, baseline_dir, single_dir, double_dir
        )
        for episode_idx in range(args.episodes):
            obs, _, available_actions = eval_envs.reset()
            runtimes = {
                name: bundle.reset_runtime(int(obs.shape[0]), runner.num_agents)
                for name, bundle in policies.items()
            }
            controller = _rollout.StageController(
                current_stage=args.initial_stage,
                min_hold_steps=max(args.min_stage_hold_steps, 0),
            )
            episode_reward = 0.0
            stage_switches = 0
            steps_survived = 0
            metric_series = {
                name: []
                for name in (
                    "average_voltage_deviation", "average_voltage", "totally_controllable_ratio",
                    "total_line_loss", "q_loss",
                )
            }
            episode_sgen_rows: list[dict[str, Any]] = []
            coverage_counts = {"sgen_safe": 0, "all_bus_safe": 0, "sgen_preferred": 0}

            for step_idx in range(args.max_cycles):
                decision = select_heuristic_stage(
                    root_env,
                    voltage_deviation_threshold=args.voltage_deviation_threshold,
                )
                current_stage, switched = controller.observe(decision.target_stage, step_idx)
                stage_switches += int(switched)
                decision_rows.append({
                    "episode_idx": episode_idx,
                    "step": step_idx,
                    "target_stage": decision.target_stage,
                    "confirmed_stage": current_stage,
                    "switched": int(switched),
                    "deviating_bus_count": len(decision.deviating_bus_ids),
                    "deviating_bus_ids": ",".join(map(str, decision.deviating_bus_ids)),
                    "max_abs_voltage_deviation": decision.max_abs_voltage_deviation,
                })
                actions = _rollout.run_policy_step(
                    policies[current_stage], runtimes[current_stage], obs, available_actions
                )
                obs, available_actions, reward_value, done, infos = _rollout.step_env(eval_envs, actions)
                episode_reward += reward_value
                steps_survived += 1
                for name, value in _compare.collect_compare_step_metrics(infos).items():
                    if value is not None:
                        metric_series[name].append(value)
                step_sgen_rows = _compare.collect_sgen_voltage_rows(
                    root_env, method="heuristic_stage_switched", episode_idx=episode_idx,
                    step_idx=step_idx, sgen_to_bus=sgen_to_bus,
                )
                episode_sgen_rows.extend(step_sgen_rows)
                sgen_series_rows.extend(step_sgen_rows)
                for name, flag in _compare.collect_voltage_coverage_flags(root_env, sgen_to_bus).items():
                    coverage_counts[name] += flag
                if done:
                    break

            result = _compare.EpisodeResult(
                method="heuristic_stage_switched", episode_idx=episode_idx, seed=args.seed,
                steps_survived=steps_survived, episode_reward=episode_reward,
                stage_switches=stage_switches, final_stage=controller.current_stage, llm_calls=0,
            )
            results.append(result)
            episode_summary_rows = _compare.summarize_episode_sgen_rows(episode_sgen_rows)
            sgen_summary_rows.extend(episode_summary_rows)
            metric_rows.append({
                **asdict(result),
                **_compare.summarize_numeric_series(metric_series),
                "sgen_total_voltage_violations": int(sum(row["n_violations"] for row in episode_summary_rows)),
                "sgen_violating_count": int(sum(row["n_violations"] > 0 for row in episode_summary_rows)),
                **{
                    f"{name}_coverage_pct": 100.0 * count / args.max_cycles if args.max_cycles else 0.0
                    for name, count in coverage_counts.items()
                },
                "lm60_pct": 100.0 if coverage_counts["all_bus_safe"] >= 0.60 * args.max_cycles else 0.0,
                "lm65_pct": 100.0 if coverage_counts["all_bus_safe"] >= 0.65 * args.max_cycles else 0.0,
                "lm70_pct": 100.0 if coverage_counts["all_bus_safe"] >= 0.70 * args.max_cycles else 0.0,
            })
    finally:
        if hasattr(eval_envs, "close"):
            eval_envs.close()
        runner.close()

    summary = {
        "method": "heuristic_stage_switched",
        "rule": "0 个 |vm_pu - 1.0| > threshold: balanced；1 个: redistribution；>1 个: stabilization",
        "voltage_deviation_threshold": args.voltage_deviation_threshold,
        "checkpoints": {"balanced": str(baseline_dir), "redistribution": str(single_dir), "stabilization": str(double_dir)},
        "rollout": asdict(_compare.summarize("heuristic_stage_switched", results)),
        "mapdn_metrics": _compare.average_metric_dicts(metric_rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(output_dir / "episode_metrics.csv", metric_rows)
    write_csv(output_dir / "episode_sgen_voltage_summary.csv", sgen_summary_rows)
    write_csv(output_dir / "episode_sgen_voltage_series.csv", sgen_series_rows)
    write_csv(output_dir / "stage_decisions.csv", decision_rows)
    (output_dir / "summary.md").write_text(
        "# MAPDN Heuristic Stage-Switched Compare\n\n"
        "- 规则：0 个越限母线使用 `balanced`；1 个使用 `redistribution`；多个使用 `stabilization`。\n"
        f"- 电压偏差阈值：`{args.voltage_deviation_threshold}` pu（严格大于）。\n"
        "- 不调用任何 LLM；逐步决策见 `stage_decisions.csv`。\n",
        encoding="utf-8",
    )
    print(f"heuristic outputs: {output_dir}")
    return results, metric_rows, sgen_summary_rows, sgen_series_rows, decision_rows


def main() -> None:
    args = parse_args()
    evaluate_heuristic_method(args, args.output_dir)


if __name__ == "__main__":
    main()
