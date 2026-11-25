#!/usr/bin/env python
"""批量比较 SUMO 3x3 三阶段策略与多个 LLM stage-switch 方法。

与 MultiWalker 的批量 runner 不同，本脚本只纳入与当前 3x3、9 路口场景
兼容的 MAPPO checkpoint，以及当前训练完成的 3x3 HAPPO balanced。仓库中的
历史 SUMO HAPPO/HASAC balanced 使用另一套 4x4 环境，直接混入会导致
observation/action space 不匹配，因而不做伪比较。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.sumo.sumo_llm_stage_switched_compare import evaluate_method
from scripts.sumo.sumo_llm_stage_switched_rollout import setup_llm_env
from scripts.sumo.sumo_stage_switch_common import (
    BALANCED_CHECKPOINT,
    STABILIZATION_STAGE_CHECKPOINT,
    REDISTRIBUTION_STAGE_CHECKPOINT,
    EpisodeResult,
    load_checkpoint_config,
    resolve_checkpoint_dir,
    resolve_optional_checkpoint,
    resolve_output_dir,
    summarize,
)

DEFAULT_LLM_BASE_URL = "https://api.gpt.ge/v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
HAPPO_BASELINE_CHECKPOINT = REPO_ROOT / "sources/new_arch/results/260723/1538/45-970-sumo/train/result/models"
DEFAULT_LLM_MODELS = [
    "gpt-5.6-sol",
    "kimi-k3",
    "claude-sonnet-5",
    "claude-opus-4-8",
]
SYSTEM_WAIT_SAFE_THRESHOLDS = (500, 1_000, 2_000, 3_000, 4_000, 5_000)
AK_REQUIRED_STABILITY_PCT = 80.0


@dataclass(frozen=True)
class StaticPolicySpec:
    """在完整三阶段 SUMO 工况中始终使用同一个策略的对照组。"""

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
    checkpoint: str
    llm_model: str
    llm_base_url: str
    mean_reward: float
    mean_steps: float
    mean_stage_switches: float
    total_waiting_time_avg: float
    total_waiting_time_max: float
    waiting_time_avg: float
    queue_length_avg: float
    average_speed_avg: float
    congestion_success_rate_pct: float
    vehicle_low_wait_rate_pct: float
    peak_congested_vehicle_count_avg: float
    output_dir: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量运行 SUMO 3x3 静态策略 / 人工切换 / 多 LLM 切换 compare"
    )
    parser.add_argument("--episodes", type=int, default=10, help="每种方法的评测 episode 数")
    parser.add_argument(
        "--congested-waiting-time-threshold",
        type=float,
        default=500.0,
        help="当前累计等待达到该秒数的车辆视为堵车车",
    )
    parser.add_argument(
        "--success-max-congested-vehicles",
        type=int,
        default=3,
        help="单个 episode 峰值堵车车数不超过该值时计为成功",
    )
    parser.add_argument(
        "--vehicle-waiting-time-threshold",
        type=float,
        default=500.0,
        help="峰值等待低于该秒数的车辆计入低等待车辆比例",
    )
    parser.add_argument(
        "--ak-required-stability-pct",
        type=float,
        default=AK_REQUIRED_STABILITY_PCT,
        help="AK 指标中，episode 达标所需的最小“系统等待不超过阈值”控制步占比",
    )
    parser.add_argument("--seed", type=int, default=1, help="所有方法共用的 SUMO 随机种子")
    parser.add_argument("--balanced-checkpoint", type=Path, default=BALANCED_CHECKPOINT)
    parser.add_argument("--redistribution-checkpoint", type=Path, default=REDISTRIBUTION_STAGE_CHECKPOINT)
    parser.add_argument("--stabilization-checkpoint", type=Path, default=STABILIZATION_STAGE_CHECKPOINT)
    parser.add_argument(
        "--happo-baseline-checkpoint",
        type=Path,
        default=HAPPO_BASELINE_CHECKPOINT,
        help="当前 3x3 自然车流 HAPPO baseline checkpoint",
    )
    parser.add_argument(
        "--static-variants",
        nargs="+",
        choices=["balanced", "redistribution", "stabilization", "happo"],
        default=["balanced", "happo"],
        help="始终使用单一 checkpoint 的对照方法；均在相同完整工况下评估",
    )
    parser.add_argument(
        "--llm-models",
        nargs="+",
        default=DEFAULT_LLM_MODELS,
        help="要比较的 LLM 模型；角色识别和 stage 决策使用同一个模型",
    )
    parser.add_argument("--llm-base-url", default=DEFAULT_LLM_BASE_URL)
    parser.add_argument(
        "--include-without-role-llm",
        action="store_true",
        help="追加关闭角色 LLM 的消融实验",
    )
    parser.add_argument(
        "--include-without-stage-switch-llm",
        action="store_true",
        help="追加关闭阶段 LLM 的规则切换消融实验",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--skip-stage-switched",
        action="store_true",
        help="不运行人工 stage-switch 对照组",
    )

    parser.add_argument(
        "--include-heuristic-stage-switch",
        action="store_true",
        help="追加无需 LLM、按实时入向排队规则切换的对照组",
    )
    # 以下环境参数必须对所有方法保持一致，否则交通指标不可横向比较。
    parser.add_argument("--max-cycles", type=int, default=500)
    parser.add_argument("--normal-end", type=int, default=100)
    parser.add_argument("--surge-start", type=int, default=100)
    parser.add_argument("--delay-start", type=int, default=250)
    parser.add_argument("--delay-end", type=int, default=400)
    parser.add_argument("--continuous-rate", type=float, default=15.0)
    parser.add_argument("--delay-steps", type=int, default=2)
    parser.add_argument("--fault-trigger-interval", type=int, default=10)
    parser.add_argument("--faulty-ts-candidates", default="0,1,2,3,6,7,8")

    parser.add_argument("--llm-frequency", type=int, default=50)
    parser.add_argument("--llm-step-offset", type=int, default=20)
    parser.add_argument("--stage-selector-mode", choices=["llm"], default="llm")
    parser.add_argument("--min-stage-hold-steps", type=int, default=0)
    parser.add_argument(
        "--emergency-queue-threshold",
        type=float,
        default=0.50,
        help="任一入向方向排队比例达到该值时，该路口记为紧急（0~1）",
    )
    parser.add_argument("--heuristic-frequency", type=int, default=50)
    parser.add_argument("--heuristic-step-offset", type=int, default=20)
    parser.add_argument(
        "--initial-stage",
        choices=["balanced", "redistribution", "stabilization"],
        default="balanced",
    )
    return parser.parse_args()


def method_output_dir(root: Path, method_name: str) -> Path:
    return root / method_name


def copy_args(args: argparse.Namespace, **updates: Any) -> argparse.Namespace:
    values = vars(args).copy()
    values.update(updates)
    return argparse.Namespace(**values)


def build_static_specs(args: argparse.Namespace) -> list[StaticPolicySpec]:
    checkpoints = {
        "balanced": resolve_checkpoint_dir(args.balanced_checkpoint),
        "redistribution": resolve_optional_checkpoint(args.redistribution_checkpoint, REDISTRIBUTION_STAGE_CHECKPOINT),
        "stabilization": resolve_optional_checkpoint(args.stabilization_checkpoint, STABILIZATION_STAGE_CHECKPOINT),
        "happo": resolve_checkpoint_dir(args.happo_baseline_checkpoint),
    }
    algos = {
        "balanced": "mappo",
        "redistribution": "mappo",
        "stabilization": "mappo",
        "happo": "happo",
    }
    descriptions = {
        "balanced": "3x3 自然 balanced，完整工况中不切换策略",
        "redistribution": "surge 专项策略，完整工况中不切换策略",
        "stabilization": "delay 专项策略，完整工况中不切换策略",
        "happo": "3x3 自然车流 HAPPO balanced，完整工况中不切换策略",
    }
    return [
        StaticPolicySpec(
            name=f"static_{variant}",
            algo=algos[variant],
            checkpoint=checkpoints[variant],
            description=descriptions[variant],
        )
        for variant in args.static_variants
    ]


def build_llm_specs(args: argparse.Namespace) -> list[LLMMethodSpec]:
    specs = [
        LLMMethodSpec(
            name=f"llm_stage_switched__{model}",
            model=model,
            base_url=args.llm_base_url,
        )
        for model in args.llm_models
    ]
    for model in args.llm_models:
        if args.include_without_role_llm:
            specs.append(
                LLMMethodSpec(
                    name=f"llm_stage_switched_without_role_llm__{model}",
                    model=model,
                    base_url=args.llm_base_url,
                    family="llm_without_role",
                    disable_role_llm=True,
                )
            )
        if args.include_without_stage_switch_llm:
            specs.append(
                LLMMethodSpec(
                    name=f"llm_stage_switched_without_stage_llm__{model}",
                    model=model,
                    base_url=args.llm_base_url,
                    family="llm_without_stage",
                    disable_stage_switch_llm=True,
                )
            )
    return specs


def rename_method(
    method_name: str,
    results: list[EpisodeResult],
    metric_rows: list[dict[str, Any]],
) -> None:
    """复用原 compare 的 balanced 路径时，将结果标签改为 runner 的方法名。"""

    for result in results:
        result.method = method_name
    for row in metric_rows:
        row["method"] = method_name


def write_single_method_outputs(
    output_dir: Path,
    method_name: str,
    results: list[EpisodeResult],
    metric_rows: list[dict[str, Any]],
    traffic_summary: dict[str, float],
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "method": asdict(summarize(method_name, results)),
        "traffic_metrics": traffic_summary,
        "config": config,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fieldnames = sorted({key for row in metric_rows for key in row})
    with (output_dir / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metric_rows)


def row_from_results(
    method: str,
    family: str,
    checkpoint: Path,
    llm_model: str,
    llm_base_url: str,
    results: list[EpisodeResult],
    traffic_summary: dict[str, float],
    output_dir: Path,
) -> BatchSummaryRow:
    rollout = summarize(method, results)
    return BatchSummaryRow(
        method=method,
        family=family,
        checkpoint=str(checkpoint),
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        mean_reward=rollout.mean_reward,
        mean_steps=rollout.mean_steps,
        mean_stage_switches=rollout.mean_stage_switches,
        total_waiting_time_avg=traffic_summary.get("system_total_waiting_time_avg", 0.0),
        total_waiting_time_max=traffic_summary.get("system_total_waiting_time_max", 0.0),
        waiting_time_avg=traffic_summary.get("waiting_time_avg", 0.0),
        queue_length_avg=traffic_summary.get("queue_length_avg", 0.0),
        average_speed_avg=traffic_summary.get("average_speed_avg", 0.0),
        congestion_success_rate_pct=traffic_summary.get("congestion_success_rate_pct", 0.0),
        vehicle_low_wait_rate_pct=traffic_summary.get("vehicle_low_wait_rate_pct", 0.0),
        peak_congested_vehicle_count_avg=traffic_summary.get("peak_congested_vehicle_count_avg", 0.0),
        output_dir=str(output_dir),
    )


def system_wait_not_exceedance_pct(row: BatchSummaryRow, threshold: int) -> float:
    """返回系统总等待时间不超过阈值的控制步占比。"""

    summary_path = Path(row.output_dir) / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    traffic_metrics = summary["traffic_metrics"]
    total_steps = float(traffic_metrics.get("system_total_waiting_time_cnt", 0.0))
    exceedance_steps = float(
        traffic_metrics.get(f"system_total_waiting_time > {threshold}", 0.0)
    )
    if total_steps == 0.0:
        return 0.0
    return 100.0 * (total_steps - exceedance_steps) / total_steps


def ak_success_rate_pct(
    row: BatchSummaryRow, threshold: int, required_stability_pct: float
) -> float:
    """返回至少 required_stability_pct 控制步不超过阈值的 episode 占比。"""

    episode_metrics_path = Path(row.output_dir) / "episode_metrics.csv"
    with episode_metrics_path.open(newline="", encoding="utf-8") as f:
        episode_rows = list(csv.DictReader(f))
    if not episode_rows:
        return 0.0

    successful_episodes = 0
    for episode_row in episode_rows:
        total_steps = float(episode_row.get("system_total_waiting_time_cnt", 0.0))
        exceedance_steps = float(
            episode_row.get(f"system_total_waiting_time > {threshold}", 0.0)
        )
        stability_pct = (
            100.0 * (total_steps - exceedance_steps) / total_steps
            if total_steps > 0.0
            else 0.0
        )
        successful_episodes += stability_pct >= required_stability_pct
    return 100.0 * successful_episodes / len(episode_rows)


def write_batch_outputs(output_dir: Path, args: argparse.Namespace, rows: list[BatchSummaryRow]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    serialized_rows = [asdict(row) for row in rows]
    (output_dir / "batch_summary.json").write_text(
        json.dumps(
            {
                "scenario": {
                    "network": "3x3",
                    "reward": "pressure (team reward)",
                    "seed": args.seed,
                    "normal_end": args.normal_end,
                    "surge_start": args.surge_start,
                    "delay_start": args.delay_start,
                    "delay_end": args.delay_end,
                    "continuous_rate": args.continuous_rate,
                    "delay_steps": args.delay_steps,
                    "fault_trigger_interval": args.fault_trigger_interval,
                    "faulty_ts_candidates": args.faulty_ts_candidates,
                    "congested_waiting_time_threshold": args.congested_waiting_time_threshold,
                    "success_max_congested_vehicles": args.success_max_congested_vehicles,
                    "vehicle_waiting_time_threshold": args.vehicle_waiting_time_threshold,
                },
                "methods": serialized_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with (output_dir / "batch_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(serialized_rows[0]))
        writer.writeheader()
        writer.writerows(serialized_rows)

    md_lines = [
        "# SUMO 3x3 Batch Stage-Switched Compare",
        "",
        "所有方法使用同一 3x3 路网、相同 seed 和完整三阶段工况；SUMO 的 `pressure` 是团队奖励，",
        "因此 reward 仅作辅助指标，优先比较等待时间、排队长度与平均速度。",
        "",
        "| method | family | congestion success | vehicles < wait threshold | peak congested cars | mean reward | total wait avg | queue avg | speed avg |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            f"| {row.method} | {row.family} | {row.congestion_success_rate_pct:.1f}% | "
            f"{row.vehicle_low_wait_rate_pct:.1f}% | {row.peak_congested_vehicle_count_avg:.2f} | "
            f"{row.mean_reward:.3f} | {row.total_waiting_time_avg:.2f} | "
            f"{row.queue_length_avg:.2f} | {row.average_speed_avg:.2f} |"
        )
    md_lines.extend(
        [
            "",
            "系统总等待时间不超过阈值的控制步占比：",
            "| method | "
            + " | ".join(f"≤{threshold}" for threshold in SYSTEM_WAIT_SAFE_THRESHOLDS)
            + " |",
            "|---|" + "|".join("---:" for _ in SYSTEM_WAIT_SAFE_THRESHOLDS) + "|",
        ]
    )
    for row in rows:
        values = " | ".join(
            f"{system_wait_not_exceedance_pct(row, threshold):.1f}%"
            for threshold in SYSTEM_WAIT_SAFE_THRESHOLDS
        )
        md_lines.append(f"| {row.method} | {values} |")
    md_lines.extend(
        [
            "",
            f"Episode 成功率（AK@阈值({args.ak_required_stability_pct:g})）：",
            "| method | "
            + " | ".join(f"AK@{threshold}" for threshold in SYSTEM_WAIT_SAFE_THRESHOLDS)
            + " |",
            "|---|" + "|".join("---:" for _ in SYSTEM_WAIT_SAFE_THRESHOLDS) + "|",
        ]
    )
    for row in rows:
        values = " | ".join(
            f"{ak_success_rate_pct(row, threshold, args.ak_required_stability_pct):.1f}%"
            for threshold in SYSTEM_WAIT_SAFE_THRESHOLDS
        )
        md_lines.append(f"| {row.method} | {values} |")
    md_lines.extend(
        [
            "",
            "说明：",
            f"- AK@阈值({args.ak_required_stability_pct:g})：一个 episode 中，`system_total_waiting_time` 不超过该阈值的控制步占比达到 {args.ak_required_stability_pct:g}% 才记为成功；表中是成功 episode 占比。",
            f"- 成功率：峰值“堵车车”（累计等待 ≥ {args.congested_waiting_time_threshold:g} 秒）不超过 {args.success_max_congested_vehicles} 辆的 episode 占比。",
            "- `heuristic_stage_switched` 不调用 LLM：任一入向方向排队比例 >= 阈值的路口记为紧急；1 个紧急路口选 redistribution，2 个及以上选 stabilization。",
            f"- 低等待车辆比例：每个 episode 内峰值等待 < {args.vehicle_waiting_time_threshold:g} 秒的唯一车辆占比，再对 episodes 取均值。",
            "- 系统阈值表由既有 `system_total_waiting_time > 阈值` 的控制步计数取补集并换算为百分比；原始计数仍保留在每个方法的 `summary.json`。",
            "- `static_*` 始终使用一个 checkpoint，检验各专项策略跨工况的泛化能力。",
            "- `stage_switched` 按真实工况边界切换 balanced/redistribution/stabilization 三套策略。",
            "- 每个 `llm_stage_switched__*` 使用对应模型同时完成节点角色识别与策略阶段选择。",
            "- `static_happo` 是当前 3x3 自然车流 HAPPO balanced；历史 4x4 HAPPO/HASAC checkpoint 未纳入。",
        ]
    )
    (output_dir / "batch_summary.md").write_text("\n".join(md_lines), encoding="utf-8")


def evaluate(
    method: str,
    args: argparse.Namespace,
    baseline_cfg: dict[str, Any],
    single_cfg: dict[str, Any],
    double_cfg: dict[str, Any],
    baseline_dir: Path,
    single_dir: Path,
    double_dir: Path,
) -> tuple[list[EpisodeResult], list[dict[str, Any]], dict[str, float]]:
    return evaluate_method(
        method,
        args,
        baseline_cfg,
        single_cfg,
        double_cfg,
        baseline_dir,
        single_dir,
        double_dir,
    )


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args.output_dir, "compare_runner")
    static_specs = build_static_specs(args)
    llm_specs = build_llm_specs(args)
    single_dir = resolve_optional_checkpoint(args.redistribution_checkpoint, REDISTRIBUTION_STAGE_CHECKPOINT)
    double_dir = resolve_optional_checkpoint(args.stabilization_checkpoint, STABILIZATION_STAGE_CHECKPOINT)
    single_cfg = load_checkpoint_config(single_dir)
    double_cfg = load_checkpoint_config(double_dir)
    rows: list[BatchSummaryRow] = []

    for spec in static_specs:
        spec_args = copy_args(args, algo=spec.algo, balanced_checkpoint=spec.checkpoint)
        baseline_cfg = load_checkpoint_config(spec.checkpoint)
        if spec.algo == "happo":
            # evaluate_method 会预加载 redistribution/stabilization policy；静态 HAPPO rollout
            # 实际只使用 balanced policy，故以同一 HAPPO checkpoint 填充未使用槽位。
            static_single_cfg = baseline_cfg
            static_double_cfg = baseline_cfg
            static_single_dir = spec.checkpoint
            static_double_dir = spec.checkpoint
        else:
            static_single_cfg = single_cfg
            static_double_cfg = double_cfg
            static_single_dir = single_dir
            static_double_dir = double_dir
        results, metric_rows, traffic_summary = evaluate(
            "balanced",
            spec_args,
            baseline_cfg,
            static_single_cfg,
            static_double_cfg,
            spec.checkpoint,
            static_single_dir,
            static_double_dir,
        )
        rename_method(spec.name, results, metric_rows)
        method_output = method_output_dir(output_dir, spec.name)
        write_single_method_outputs(
            method_output,
            spec.name,
            results,
            metric_rows,
            traffic_summary,
            {
                "algo": spec.algo,
                "checkpoint": str(spec.checkpoint),
                "description": spec.description,
            },
        )
        rows.append(
            row_from_results(
                spec.name,
                "static_policy",
                spec.checkpoint,
                "",
                "",
                results,
                traffic_summary,
                method_output,
            )
        )

    baseline_dir = resolve_checkpoint_dir(args.balanced_checkpoint)
    baseline_cfg = load_checkpoint_config(baseline_dir)
    if not args.skip_stage_switched:
        stage_args = copy_args(args, algo="mappo", balanced_checkpoint=baseline_dir)
        stage_results, stage_metric_rows, stage_traffic_summary = evaluate(
            "stage_switched",
            stage_args,
            baseline_cfg,
            single_cfg,
            double_cfg,
            baseline_dir,
            single_dir,
            double_dir,
        )
        stage_output = method_output_dir(output_dir, "stage_switched")
        write_single_method_outputs(
            stage_output,
            "stage_switched",
            stage_results,
            stage_metric_rows,
            stage_traffic_summary,
            {"balanced": str(baseline_dir), "redistribution": str(single_dir), "stabilization": str(double_dir)},
        )
        rows.append(
            row_from_results(
                "stage_switched",
                "manual_stage_switch",
                baseline_dir,
                "",
                "",
                stage_results,
                stage_traffic_summary,

                stage_output,
            )
        )

    if args.include_heuristic_stage_switch:
        heuristic_args = copy_args(args, algo="mappo", balanced_checkpoint=baseline_dir)
        heuristic_results, heuristic_metric_rows, heuristic_traffic_summary = evaluate(
            "heuristic_stage_switched",
            heuristic_args,
            baseline_cfg,
            single_cfg,
            double_cfg,
            baseline_dir,
            single_dir,
            double_dir,
        )
        heuristic_output = method_output_dir(output_dir, "heuristic_stage_switched")
        write_single_method_outputs(
            heuristic_output,
            "heuristic_stage_switched",
            heuristic_results,
            heuristic_metric_rows,
            heuristic_traffic_summary,
            {
                "balanced": str(baseline_dir),
                "redistribution": str(single_dir),
                "stabilization": str(double_dir),
                "emergency_queue_threshold": args.emergency_queue_threshold,
                "heuristic_frequency": args.heuristic_frequency,
                "heuristic_step_offset": args.heuristic_step_offset,
            },
        )
        rows.append(
            row_from_results(
                "heuristic_stage_switched",
                "queue_rule_stage_switch",
                baseline_dir,
                "",
                "",
                heuristic_results,
                heuristic_traffic_summary,
                heuristic_output,
            )
        )
    for spec in llm_specs:
        llm_args = copy_args(
            args,
            algo="mappo",
            balanced_checkpoint=baseline_dir,
            llm_model=spec.model,
            llm_base_url=spec.base_url,
            stage_switch_llm_model=spec.model,
            stage_switch_llm_base_url=spec.base_url,
            disable_role_llm=spec.disable_role_llm,
            disable_stage_switch_llm=spec.disable_stage_switch_llm,
        )
        method_output = method_output_dir(output_dir, spec.name)
        setup_llm_env(spec.model, spec.base_url)
        os.environ["STAGE_SWITCH_LLM_LOG_PATH"] = str(method_output / "stage_switch_llm.jsonl")
        os.environ["LLM_TRACE_DIR"] = str(method_output / "llm_traces")
        results, metric_rows, traffic_summary = evaluate(
            "llm_stage_switched",
            llm_args,
            baseline_cfg,
            single_cfg,
            double_cfg,
            baseline_dir,
            single_dir,
            double_dir,
        )
        rename_method(spec.name, results, metric_rows)
        write_single_method_outputs(
            method_output,
            spec.name,
            results,
            metric_rows,
            traffic_summary,
            {"llm_model": spec.model, "llm_base_url": spec.base_url, "disable_role_llm": spec.disable_role_llm, "disable_stage_switch_llm": spec.disable_stage_switch_llm},
        )
        rows.append(
            row_from_results(
                spec.name,
                spec.family,
                baseline_dir,
                spec.model,
                spec.base_url,
                results,
                traffic_summary,
                method_output,
            )
        )

    write_batch_outputs(output_dir, args, rows)
    print(f"batch outputs: {output_dir}")


if __name__ == "__main__":
    main()
