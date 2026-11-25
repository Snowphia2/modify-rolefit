#!/usr/bin/env python
"""批量比较 MAPDN case33 的静态策略、规则切换与多 LLM 策略切换。

复用 ``mapdn_llm_stage_switched_compare`` 的真实三阶段工况，避免重复定义
playbook。除 MAPPO 的三套阶段策略外，也评测同一 case33 原始观测空间下的
HAPPO/HASAC balanced；它们只作为静态策略，不能与 MAPPO 阶段 actor 混切。
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

_compare = cast(Any, importlib.import_module("scripts.mapdn.mapdn_llm_stage_switched_compare"))
_rollout = cast(Any, importlib.import_module("scripts.mapdn.mapdn_llm_stage_switched_rollout"))
_heuristic = cast(Any, importlib.import_module("scripts.mapdn.mapdn_heuristic_stage_switched_compare"))

BALANCED_CHECKPOINT = _rollout.BALANCED_CHECKPOINT
REDISTRIBUTION_STAGE_CHECKPOINT = _rollout.REDISTRIBUTION_STAGE_CHECKPOINT
STABILIZATION_STAGE_CHECKPOINT = _rollout.STABILIZATION_STAGE_CHECKPOINT
HAPPO_BASELINE_CHECKPOINT = REPO_ROOT / "mmarl_models/mapdn_baseline_raw_happo/models"
HASAC_BASELINE_CHECKPOINT = REPO_ROOT / "mmarl_models/mapdn_baseline_raw_hasac/models"
DEFAULT_LLM_BASE_URL = _rollout.DEFAULT_LLM_BASE_URL
DEFAULT_LLM_MODELS = ["gpt-5.6-sol", "DeepSeek-V4-Pro", "claude-sonnet-5", "claude-opus-4-8"]


@dataclass(frozen=True)
class StaticPolicySpec:
    """完整三阶段工况中始终使用同一个 checkpoint 的对照方法。"""

    name: str
    algo: str
    checkpoint: Path
    description: str


@dataclass(frozen=True)
class LLMMethodSpec:
    name: str
    model: str
    base_url: str
    family: str = "llm_stage_switch"
    disable_role_llm: bool = False
    disable_stage_switch_llm: bool = False


@dataclass
class BatchSummaryRow:
    method: str
    family: str
    algo: str
    checkpoint: str
    llm_model: str
    llm_base_url: str
    mean_reward: float
    mean_steps: float
    mean_stage_switches: float
    mean_llm_calls: float
    voltage_deviation_avg: float
    average_voltage_avg: float
    line_loss_avg: float
    q_loss_avg: float
    sgen_voltage_violations_avg: float
    violating_sgen_count_avg: float
    sgen_safe_coverage_pct: float
    all_bus_safe_coverage_pct: float
    sgen_preferred_coverage_pct: float
    lm60_pct: float
    lm65_pct: float
    lm70_pct: float
    output_dir: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量运行 MAPDN case33 静态策略 / stage switch / 多 LLM compare"
    )
    parser.add_argument("--episodes", type=int, default=10, help="每种方法的评测 episode 数")
    parser.add_argument("--seed", type=int, default=1, help="所有方法共用的随机种子")
    parser.add_argument("--balanced-checkpoint", type=Path, default=BALANCED_CHECKPOINT)
    parser.add_argument("--redistribution-checkpoint", type=Path, default=REDISTRIBUTION_STAGE_CHECKPOINT)
    parser.add_argument("--stabilization-checkpoint", type=Path, default=STABILIZATION_STAGE_CHECKPOINT)
    parser.add_argument("--happo-baseline-checkpoint", type=Path, default=HAPPO_BASELINE_CHECKPOINT)
    parser.add_argument("--hasac-baseline-checkpoint", type=Path, default=HASAC_BASELINE_CHECKPOINT)
    parser.add_argument(
        "--static-variants",
        nargs="+",
        choices=["balanced", "happo", "hasac"],
        default=["balanced", "happo", "hasac"],
        help="完整三阶段工况中的静态策略对照组",
    )
    parser.add_argument(
        "--llm-models",
        nargs="+",
        default=DEFAULT_LLM_MODELS,
        help="角色识别和 stage 决策共用的 LLM 模型列表",
    )
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument("--include-without-role-llm", action="store_true", help="追加关闭角色 LLM 的消融实验")
    parser.add_argument("--include-without-stage-switch-llm", action="store_true", help="追加关闭阶段 LLM 的规则切换消融实验")
    parser.add_argument(
        "--include-heuristic-stage-switch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="纳入不调用 LLM、按全网越限母线数切换的规则基线（默认启用）",
    )
    parser.add_argument(
        "--heuristic-voltage-deviation-threshold",
        type=float,
        default=0.05,
        help="规则基线的单母线电压偏差阈值（pu，严格大于时计为越限）",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--llm-fire-steps", default=_rollout.DEFAULT_LLM_FIRE_STEPS)
    parser.add_argument("--initial-stage", choices=["balanced", "redistribution", "stabilization"], default="balanced")
    parser.add_argument("--min-stage-hold-steps", type=int, default=0)
    parser.add_argument("--max-cycles", type=int, default=_rollout.DEFAULT_MAX_CYCLES)
    parser.add_argument("--redistribution-load-add-min", type=float, default=_rollout.COMBINED_SINGLE_STAGE_LOAD_ADD_MIN)
    parser.add_argument("--redistribution-load-add-max", type=float, default=_rollout.COMBINED_SINGLE_STAGE_LOAD_ADD_MAX)
    parser.add_argument("--stabilization-load-add-min", type=float, default=_rollout.COMBINED_DOUBLE_STAGE_LOAD_ADD_MIN)
    parser.add_argument("--stabilization-load-add-max", type=float, default=_rollout.COMBINED_DOUBLE_STAGE_LOAD_ADD_MAX)
    parser.add_argument("--stabilization-action-reduction", type=float, default=_rollout.COMBINED_DOUBLE_ACTION_REDUCTION)
    return parser.parse_args()


def copy_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    values = vars(args).copy()
    values.update(updates)
    return argparse.Namespace(**values)


def method_output_dir(root: Path, method_name: str) -> Path:
    return root / method_name


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    return _compare.resolve_output_dir(copy_args(args, output_dir=None)) / "batch_runner"


def build_static_specs(args: argparse.Namespace) -> list[StaticPolicySpec]:
    checkpoint_map = {
        "balanced": _rollout.resolve_checkpoint_dir(args.balanced_checkpoint),
        "redistribution": _rollout.resolve_checkpoint_dir(args.redistribution_checkpoint),
        "stabilization": _rollout.resolve_checkpoint_dir(args.stabilization_checkpoint),
        "happo": _rollout.resolve_checkpoint_dir(args.happo_baseline_checkpoint),
        "hasac": _rollout.resolve_checkpoint_dir(args.hasac_baseline_checkpoint),
    }
    descriptions = {
        "balanced": "MAPPO 自然工况策略，完整三阶段工况中不切换。",
        "redistribution": "MAPPO 负荷上升专项策略，完整三阶段工况中不切换。",
        "stabilization": "MAPPO 复合工况专项策略，完整三阶段工况中不切换。",
        "happo": "HAPPO case33 原始 balanced，完整三阶段工况中不切换。",
        "hasac": "HASAC case33 原始 balanced，完整三阶段工况中不切换。",
    }
    algo_map = {"balanced": "mappo", "redistribution": "mappo", "stabilization": "mappo", "happo": "happo", "hasac": "hasac"}
    return [
        StaticPolicySpec(
            name=f"static_{variant}",
            algo=algo_map[variant],
            checkpoint=checkpoint_map[variant],
            description=descriptions[variant],
        )
        for variant in args.static_variants
    ]


def build_llm_specs(args: argparse.Namespace) -> list[LLMMethodSpec]:
    specs = [
        LLMMethodSpec(name=f"llm_stage_switched__{model}", model=model, base_url=args.llm_base_url)
        for model in args.llm_models
    ]
    for model in args.llm_models:
        if args.include_without_role_llm:
            specs.append(LLMMethodSpec(
                name=f"llm_stage_switched_without_role_llm__{model}",
                model=model,
                base_url=args.llm_base_url,
                family="llm_without_role",
                disable_role_llm=True,
            ))
        if args.include_without_stage_switch_llm:
            specs.append(LLMMethodSpec(
                name=f"llm_stage_switched_without_stage_llm__{model}",
                model=model,
                base_url=args.llm_base_url,
                family="llm_without_stage",
                disable_stage_switch_llm=True,
            ))
    return specs


def rename_method(
    method_name: str,
    results: list[Any],
    metric_rows: list[dict[str, Any]],
    sgen_summary_rows: list[dict[str, Any]],
    sgen_series_rows: list[dict[str, Any]],
) -> None:
    for result in results:
        result.method = method_name
    for rows in (metric_rows, sgen_summary_rows, sgen_series_rows):
        for row in rows:
            row["method"] = method_name


def build_static_actor(
    algo: str,
    models_dir: Path,
    raw_cfg: dict[str, Any],
    runner: Any,
) -> tuple[list[Any], int, int, bool]:
    """按 checkpoint 自身配置构造 actor，兼容 on-policy 与 HASAC。"""

    algo_args = raw_cfg["algo_args"]
    model_args = {**algo_args["model"], **algo_args["algo"]}
    share_param = bool(algo_args["algo"].get("share_param", False))
    num_agents = int(runner.num_agents)
    agent_ids = [0] if share_param else list(range(num_agents))
    actors: list[Any] = []
    for agent_id in agent_ids:
        actor = _rollout.ALGO_REGISTRY[algo](
            model_args,
            runner.envs.observation_space[agent_id],
            runner.envs.action_space[agent_id],
            device=runner.device,
        )
        state_dict = torch.load(models_dir / f"actor_agent{agent_id}.pt", map_location=runner.device)
        actor.actor.load_state_dict(state_dict)
        if hasattr(actor, "prep_rollout"):
            actor.prep_rollout()
        actors.append(actor)
    if share_param:
        actors *= num_agents
    hidden_sizes = algo_args["model"].get("hidden_sizes", [1])
    return actors, int(algo_args["model"].get("recurrent_n", 1)), int(hidden_sizes[-1]), hasattr(actors[0], "act")


def run_static_policy_step(
    actors: list[Any],
    rnn_states: np.ndarray | None,
    masks: np.ndarray | None,
    obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    actions_collector = []
    for agent_id, actor in enumerate(actors):
        if hasattr(actor, "act"):
            assert rnn_states is not None and masks is not None
            action, next_rnn_state = actor.act(
                obs[:, agent_id], rnn_states[:, agent_id], masks[:, agent_id], None, deterministic=True
            )
            rnn_states[:, agent_id] = _rollout._t2n(next_rnn_state)
        else:
            action = actor.get_actions(obs[:, agent_id], None, stochastic=False)
        actions_collector.append(_rollout._t2n(action))
    return np.asarray(actions_collector).transpose(1, 0, 2), rnn_states


def evaluate_non_mappo_static(
    method_name: str,
    spec: StaticPolicySpec,
    args: argparse.Namespace,
    raw_cfg: dict[str, Any],
    output_dir: Path,
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """在同一真实组合工况上评测 HAPPO/HASAC，不构造不兼容的阶段策略。"""

    runner = _rollout.build_primary_runner(
        args, _rollout.resolve_checkpoint_dir(args.balanced_checkpoint), output_dir
    )
    eval_envs = _rollout.get_eval_envs(runner)
    results: list[Any] = []
    metric_rows: list[dict[str, Any]] = []
    sgen_summary_rows: list[dict[str, Any]] = []
    sgen_series_rows: list[dict[str, Any]] = []
    root_env, sgen_to_bus = _compare.build_sgen_bus_mapping(eval_envs)
    try:
        actors, recurrent_n, hidden_size, is_on_policy = build_static_actor(spec.algo, spec.checkpoint, raw_cfg, runner)
        for episode_idx in range(args.episodes):
            obs, _, _ = eval_envs.reset()
            rnn_states = None
            masks = None
            if is_on_policy:
                rnn_states = np.zeros((obs.shape[0], runner.num_agents, recurrent_n, hidden_size), dtype=np.float32)
                masks = np.ones((obs.shape[0], runner.num_agents, 1), dtype=np.float32)
            episode_reward = 0.0
            steps_survived = 0
            metric_series = {name: [] for name in ("average_voltage_deviation", "average_voltage", "totally_controllable_ratio", "total_line_loss", "q_loss")}
            episode_sgen_rows: list[dict[str, Any]] = []
            coverage_counts = {"sgen_safe": 0, "all_bus_safe": 0, "sgen_preferred": 0}
            for _ in range(args.max_cycles):
                actions, rnn_states = run_static_policy_step(actors, rnn_states, masks, obs)
                obs, _, reward_value, done, infos = _rollout.step_env(eval_envs, actions)
                episode_reward += reward_value
                steps_survived += 1
                for metric_name, metric_value in _compare.collect_compare_step_metrics(infos).items():
                    if metric_value is not None:
                        metric_series[metric_name].append(metric_value)
                step_rows = _compare.collect_sgen_voltage_rows(
                    root_env, method=method_name, episode_idx=episode_idx,
                    step_idx=steps_survived - 1, sgen_to_bus=sgen_to_bus,
                )
                episode_sgen_rows.extend(step_rows)
                sgen_series_rows.extend(step_rows)
                for name, flag in _compare.collect_voltage_coverage_flags(root_env, sgen_to_bus).items():
                    coverage_counts[name] += flag
                if done:
                    break
            result = _compare.EpisodeResult(
                method=method_name, episode_idx=episode_idx, seed=args.seed,
                steps_survived=steps_survived, episode_reward=episode_reward,
                stage_switches=0, final_stage=spec.algo, llm_calls=0,
            )
            results.append(result)
            summary_rows = _compare.summarize_episode_sgen_rows(episode_sgen_rows)
            sgen_summary_rows.extend(summary_rows)
            metric_rows.append({
                **asdict(result),
                **_compare.summarize_numeric_series(metric_series),
                "sgen_total_voltage_violations": int(sum(row["n_violations"] for row in summary_rows)),
                "sgen_violating_count": int(sum(row["n_violations"] > 0 for row in summary_rows)),
                "sgen_safe_coverage_pct": 100.0 * coverage_counts["sgen_safe"] / args.max_cycles if args.max_cycles else 0.0,
                "all_bus_safe_coverage_pct": 100.0 * coverage_counts["all_bus_safe"] / args.max_cycles if args.max_cycles else 0.0,
                "sgen_preferred_coverage_pct": 100.0 * coverage_counts["sgen_preferred"] / args.max_cycles if args.max_cycles else 0.0,
                "lm60_pct": 100.0 if coverage_counts["all_bus_safe"] >= 0.60 * args.max_cycles else 0.0,
                "lm65_pct": 100.0 if coverage_counts["all_bus_safe"] >= 0.65 * args.max_cycles else 0.0,
                "lm70_pct": 100.0 if coverage_counts["all_bus_safe"] >= 0.70 * args.max_cycles else 0.0,
            })
    finally:
        if hasattr(eval_envs, "close"):
            eval_envs.close()
        runner.close()
    return results, metric_rows, sgen_summary_rows, sgen_series_rows


def average_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return _compare.average_metric_dicts(rows)


def write_single_method_outputs(
    output_dir: Path,
    method_name: str,
    results: list[Any],
    metric_rows: list[dict[str, Any]],
    sgen_summary_rows: list[dict[str, Any]],
    sgen_series_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "rollout": asdict(_compare.summarize(method_name, results)),
        "mapdn_metrics": average_metrics(metric_rows),
        "config": config,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for filename, rows in (
        ("episode_metrics.csv", metric_rows),
        ("episode_sgen_voltage_summary.csv", sgen_summary_rows),
        ("episode_sgen_voltage_series.csv", sgen_series_rows),
    ):
        if not rows:
            continue
        csv_rows = [
            {key: value for key, value in row.items() if key not in {"lm60_pct", "lm65_pct", "lm70_pct"}}
            if filename == "episode_metrics.csv"
            else row
            for row in rows
        ]
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=sorted({key for row in csv_rows for key in row}))
            writer.writeheader()
            writer.writerows(csv_rows)


def row_from_results(
    method: str, family: str, algo: str, checkpoint: Path, llm_model: str,
    llm_base_url: str, results: list[Any], metric_rows: list[dict[str, Any]], output_dir: Path,
) -> BatchSummaryRow:
    rollout = _compare.summarize(method, results)
    metrics = average_metrics(metric_rows)
    return BatchSummaryRow(
        method=method, family=family, algo=algo, checkpoint=str(checkpoint),
        llm_model=llm_model, llm_base_url=llm_base_url,
        mean_reward=rollout.mean_reward, mean_steps=rollout.mean_steps,
        mean_stage_switches=rollout.mean_stage_switches, mean_llm_calls=rollout.mean_llm_calls,
        voltage_deviation_avg=metrics.get("average_voltage_deviation_avg", 0.0),
        average_voltage_avg=metrics.get("average_voltage_avg", 0.0),
        line_loss_avg=metrics.get("total_line_loss_avg", 0.0),
        q_loss_avg=metrics.get("q_loss_avg", 0.0),
        sgen_voltage_violations_avg=metrics.get("sgen_total_voltage_violations", 0.0),
        violating_sgen_count_avg=metrics.get("sgen_violating_count", 0.0),
        sgen_safe_coverage_pct=metrics.get("sgen_safe_coverage_pct", 0.0),
        all_bus_safe_coverage_pct=metrics.get("all_bus_safe_coverage_pct", 0.0),
        sgen_preferred_coverage_pct=metrics.get("sgen_preferred_coverage_pct", 0.0),
        lm60_pct=metrics.get("lm60_pct", 0.0),
        lm65_pct=metrics.get("lm65_pct", 0.0),
        lm70_pct=metrics.get("lm70_pct", 0.0),
        output_dir=str(output_dir),
    )


def write_batch_outputs(output_dir: Path, args: argparse.Namespace, rows: list[BatchSummaryRow]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    serialized = [asdict(row) for row in rows]
    (output_dir / "batch_summary.json").write_text(
        json.dumps({"scenario": "case33_3min_final 三阶段真实扰动", "seed": args.seed, "methods": serialized}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    csv_serialized = [{key: value for key, value in row.items() if key not in {"lm60_pct", "lm65_pct", "lm70_pct"}} for row in serialized]
    with (output_dir / "batch_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(csv_serialized[0]))
        writer.writeheader()
        writer.writerows(csv_serialized)
    lines = [
        "# MAPDN case33 Batch Stage-Switched Compare", "",
        "所有方法使用同一个 case33 三阶段真实扰动。奖励仅为辅助指标；优先比较电压偏差、sgen 越限、线损和无功损耗。", "",
        "| method | family | algo | reward | steps | switches | voltage dev | avg voltage | line loss | q loss | sgen violations | violating sgens | sgen safe | all-bus safe | sgen preferred | LM60 | LM65 | LM70 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row.method} | {row.family} | {row.algo} | {row.mean_reward:.3f} | {row.mean_steps:.1f} | "
            f"{row.mean_stage_switches:.2f} | {row.voltage_deviation_avg:.6f} | {row.average_voltage_avg:.6f} | "
            f"{row.line_loss_avg:.6f} | {row.q_loss_avg:.6f} | {row.sgen_voltage_violations_avg:.2f} | {row.violating_sgen_count_avg:.2f} | "
            f"{row.sgen_safe_coverage_pct:.2f}% | {row.all_bus_safe_coverage_pct:.2f}% | {row.sgen_preferred_coverage_pct:.2f}% | "
            f"{row.lm60_pct:.2f}% | {row.lm65_pct:.2f}% | {row.lm70_pct:.2f}% |"
        )
    lines.extend([
        "", "说明：",
        "- `static_*` 全程只用一个 checkpoint，检验跨工况泛化；HAPPO/HASAC 不参与 actor 混切。",
        "- `stage_switched` 在真实窗口边界切换三套 MAPPO 专项策略。",
        "- `heuristic_stage_switched` 不调用 LLM；逐步按全网 |vm_pu - 1.0| > 0.05 的母线数切换。",
        "- `llm_stage_switched__*` 使用对应模型同时进行角色识别与阶段选择。",
        "- 每个方法目录保留 episode 级指标、逐 sgen 汇总和逐步电压时序。",
    ])
    (output_dir / "batch_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_mappo_static(
    spec: StaticPolicySpec, args: argparse.Namespace, single_cfg: dict[str, Any], double_cfg: dict[str, Any],
    single_dir: Path, double_dir: Path, output_dir: Path,
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    spec_args = copy_args(args, algo="mappo", balanced_checkpoint=spec.checkpoint)
    return _compare.evaluate_method(
        "balanced", spec_args, _rollout.parse_fire_steps(spec_args.llm_fire_steps), _rollout.load_checkpoint_config(spec.checkpoint), single_cfg, double_cfg,
        spec.checkpoint, single_dir, double_dir, output_dir,
    )


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args)
    static_specs = build_static_specs(args)
    llm_specs = build_llm_specs(args)
    single_dir = _rollout.resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = _rollout.resolve_checkpoint_dir(args.stabilization_checkpoint)
    single_cfg = _rollout.load_checkpoint_config(single_dir)
    double_cfg = _rollout.load_checkpoint_config(double_dir)
    rows: list[BatchSummaryRow] = []

    for spec in static_specs:
        method_output = method_output_dir(output_dir, spec.name)
        raw_cfg = _rollout.load_checkpoint_config(spec.checkpoint)
        if spec.algo == "mappo":
            results, metric_rows, sgen_summary_rows, sgen_series_rows = evaluate_mappo_static(
                spec, args, single_cfg, double_cfg, single_dir, double_dir, method_output
            )
            rename_method(spec.name, results, metric_rows, sgen_summary_rows, sgen_series_rows)
        else:
            results, metric_rows, sgen_summary_rows, sgen_series_rows = evaluate_non_mappo_static(
                spec.name, spec, args, raw_cfg, method_output
            )
        write_single_method_outputs(
            method_output, spec.name, results, metric_rows, sgen_summary_rows, sgen_series_rows,
            {"algo": spec.algo, "checkpoint": str(spec.checkpoint), "description": spec.description},
        )
        rows.append(row_from_results(spec.name, "static_policy", spec.algo, spec.checkpoint, "", "", results, metric_rows, method_output))

    baseline_dir = _rollout.resolve_checkpoint_dir(args.balanced_checkpoint)
    baseline_cfg = _rollout.load_checkpoint_config(baseline_dir)
    stage_args = copy_args(args, algo="mappo", balanced_checkpoint=baseline_dir)
    stage_output = method_output_dir(output_dir, "stage_switched")
    stage_results, stage_metrics, stage_sgen_summary, stage_sgen_series = _compare.evaluate_method(
        "stage_switched", stage_args, _rollout.parse_fire_steps(stage_args.llm_fire_steps), baseline_cfg, single_cfg, double_cfg,
        baseline_dir, single_dir, double_dir, stage_output,
    )
    write_single_method_outputs(stage_output, "stage_switched", stage_results, stage_metrics, stage_sgen_summary, stage_sgen_series, {"policy": "真实工况窗口 MAPPO 切换"})
    rows.append(row_from_results("stage_switched", "manual_stage_switch", "mappo", baseline_dir, "", "", stage_results, stage_metrics, stage_output))

    if args.include_heuristic_stage_switch:
        heuristic_output = method_output_dir(output_dir, "heuristic_stage_switched")
        heuristic_args = copy_args(
            args,
            algo="mappo",
            balanced_checkpoint=baseline_dir,
            voltage_deviation_threshold=args.heuristic_voltage_deviation_threshold,
        )
        heuristic_results, heuristic_metrics, _, _, _ = _heuristic.evaluate_heuristic_method(
            heuristic_args, heuristic_output
        )
        rows.append(
            row_from_results(
                "heuristic_stage_switched",
                "heuristic_stage_switch",
                "mappo",
                baseline_dir,
                "",
                "",
                heuristic_results,
                heuristic_metrics,
                heuristic_output,
            )
        )

    for spec in llm_specs:
        method_output = method_output_dir(output_dir, spec.name)
        llm_args = copy_args(
            args, algo="mappo", balanced_checkpoint=baseline_dir, llm_model=spec.model,
            llm_base_url=spec.base_url, stage_switch_llm_model=spec.model,
            stage_switch_llm_base_url=spec.base_url,
            disable_role_llm=spec.disable_role_llm,
            disable_stage_switch_llm=spec.disable_stage_switch_llm,
        )
        _rollout.setup_llm_env(spec.model, spec.base_url)
        os.environ["STAGE_SWITCH_LLM_LOG_PATH"] = str(method_output / "stage_switch_llm.jsonl")
        results, metric_rows, sgen_summary_rows, sgen_series_rows = _compare.evaluate_method(
            "llm_stage_switched", llm_args, _rollout.parse_fire_steps(llm_args.llm_fire_steps), baseline_cfg, single_cfg, double_cfg,
            baseline_dir, single_dir, double_dir, method_output,
        )
        rename_method(spec.name, results, metric_rows, sgen_summary_rows, sgen_series_rows)
        write_single_method_outputs(method_output, spec.name, results, metric_rows, sgen_summary_rows, sgen_series_rows, {"llm_model": spec.model, "llm_base_url": spec.base_url, "disable_role_llm": spec.disable_role_llm, "disable_stage_switch_llm": spec.disable_stage_switch_llm})
        rows.append(row_from_results(spec.name, spec.family, "mappo", baseline_dir, spec.model, spec.base_url, results, metric_rows, method_output))

    write_batch_outputs(output_dir, args, rows)
    print(f"batch outputs: {output_dir}")


if __name__ == "__main__":
    main()
