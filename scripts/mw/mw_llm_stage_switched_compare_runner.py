#!/usr/bin/env python
"""MultiWalker compare 批量 runner。

固定环境与 stage-switch 策略集合，仅批量扩展：
- 纯 balanced 方法：mappo / happo / hasac
- llm_stage_switched 方法：多组 LLM 模型
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass

import numpy as np
from pathlib import Path
import sys
from statistics import mean
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.mw.mw_heuristic_stage_switched_compare import evaluate_heuristic_method
from scripts.mw.mw_llm_stage_switched_compare import (
    EpisodeResultWithTrace,
    evaluate_method,
    resolve_output_dir,
    setup_llm_env,
    summarize_trace,
    write_outputs,
)
from scripts.mw.mw_llm_stage_switched_rollout import (
    BALANCED_CHECKPOINT,
    STABILIZATION_CHECKPOINT,
    REDISTRIBUTION_CHECKPOINT
)
from scripts.mw.mw_stage_switched_compare import (
    SURVIVAL_HORIZONS,
    _count_angle_stable_steps,
    create_primary_runner,
    get_active_pair,
    load_checkpoint_config,
    resolve_checkpoint_dir,
)
from scripts.mw.mw_llm_stage_switched_rollout import build_env_args

DEFAULT_LLM_BASE_URL = "https://api.gpt.ge/v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
HAPPO_BASELINE_CHECKPOINT = REPO_ROOT / "mmarl_models/mw_old_happo_best/models"
HASAC_BASELINE_CHECKPOINT = REPO_ROOT / "mmarl_models/mw_old_hasac_best/models"


@dataclass(frozen=True)
class BaselineMethodSpec:
    name: str
    algo: str
    checkpoint: Path


@dataclass(frozen=True)
class LLMMethodSpec:
    name: str
    model: str
    base_url: str


@dataclass
class BatchSummaryRow:
    method: str
    family: str
    algo: str
    checkpoint: str
    llm_model: str
    llm_base_url: str
    sr_rate: float
    ltsr_rate: float
    mean_reward: float
    mean_steps: float
    mean_package_dx: float
    mean_max_abs_package_angle_deg: float
    survival_at_500: float
    survival_at_600: float
    survival_at_700: float
    survival_at_800: float
    angle_stable_ratio_at_500_5deg: float
    angle_stable_ratio_at_600_5deg: float
    angle_stable_ratio_at_700_5deg: float
    angle_stable_ratio_at_800_5deg: float
    mean_llm_switches: float
    output_dir: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量运行 MultiWalker balanced / stage_switched / llm_stage_switched compare"
    )
    parser.add_argument("--episodes", type=int, default=20, help="每组评测 episode 数")
    parser.add_argument("--seed", type=int, default=1, help="基础随机种子")
    parser.add_argument(
        "--redistribution-checkpoint",
        type=Path,
        default=REDISTRIBUTION_CHECKPOINT,
        help="固定单故障 checkpoint（models 目录或其父目录）",
    )
    parser.add_argument(
        "--stabilization-checkpoint",
        type=Path,
        default=STABILIZATION_CHECKPOINT,
        help="固定双故障 checkpoint（models 目录或其父目录）",
    )
    parser.add_argument(
        "--mappo-balanced-checkpoint",
        type=Path,
        default=BALANCED_CHECKPOINT,
        help="当前 stage-switch 体系使用的 mappo balanced checkpoint",
    )
    parser.add_argument(
        "--happo-baseline-checkpoint",
        type=Path,
        default=HAPPO_BASELINE_CHECKPOINT,
        help="纯 balanced happo checkpoint",
    )
    parser.add_argument(
        "--hasac-baseline-checkpoint",
        type=Path,
        default=HASAC_BASELINE_CHECKPOINT,
        help="纯 balanced hasac checkpoint",
    )
    parser.add_argument(
        "--balanced-variants",
        nargs="+",
        choices=["mappo", "happo", "hasac"],
        default=["mappo", "happo", "hasac"],
        help="要纳入 compare 的纯 balanced 变体",
    )
    parser.add_argument(
        "--llm-models",
        nargs="+",
        default=["gpt-5.6-sol", "DeepSeek-V4-Pro", "claude-sonnet-5", "claude-opus-4-8"],
        help="要测试的 llm_stage_switched 模型列表；role 和 stage-switch 共用同一模型",
    )
    parser.add_argument(
        "--llm-base-url",
        default=DEFAULT_LLM_BASE_URL,
        help="LLM API 端点；所有 llm 模型共用",
    )
    parser.add_argument(
        "--pair",
        type=str,
        default="random",
        help="故障 pair，默认 random；也可指定为 1,2 这种固定 pair",
    )
    parser.add_argument("--max-cycles", type=int, default=1000, help="单回合最大步数")
    parser.add_argument("--primary-start", type=int, default=250)
    parser.add_argument("--primary-end", type=int, default=800)
    parser.add_argument("--secondary-start", type=int, default=500)
    parser.add_argument("--secondary-end", type=int, default=700)
    parser.add_argument("--primary-reduction", type=float, default=0.2)
    parser.add_argument("--secondary-reduction", type=float, default=0.45)
    parser.add_argument(
        "--angle-threshold-deg",
        type=float,
        default=5.0,
        help="SR 的 payload 倾角阈值（度）",
    )
    parser.add_argument(
        "--terrain-roughness",
        type=float,
        default=1.6,
        help="地面粗糙度；值越大通常地形起伏越强",
    )
    parser.add_argument(
        "--llm-frequency",
        type=int,
        default=100,
        help="每多少 env step 触发一次 LLM 角色分类",
    )
    parser.add_argument(
        "--llm-step-offset",
        type=int,
        default=20,
        help="固定周期调用的步偏移；默认 frequency=100 时在 120,220,320... 调用",
    )
    parser.add_argument(
        "--stage-selector-mode",
        choices=["llm", "rule_by_problem_count"],
        default="llm",
        help="roles -> target_stage 的路由方式",
    )
    parser.add_argument(
        "--disable-role-llm",
        action="store_true",
        help="关闭第一个角色分配 LLM；stage-switch 侧将收到“没有获取，请根据已知情况判断工况”",
    )
    parser.add_argument(
        "--disable-stage-switch-llm",
        action="store_true",
        help="关闭第二个 stage-switch LLM；改用人工规则：问题节点数=1 用 redistribution，>=2 用 stabilization，否则 balanced",
    )
    parser.add_argument(
        "--llm-trigger-angle-rad",
        type=float,
        default=0.1,
        help="|package.angle| 达到该阈值时，额外补调一次 LLM（取绝对值）",
    )
    parser.add_argument(
        "--llm-trigger-detach-coverage",
        type=float,
        default=0.05,
        help="support_coverage 低于该阈值，或已脱出包裹边缘时，额外补调一次 LLM",
    )
    parser.add_argument(
        "--llm-trigger-cooldown",
        type=int,
        default=20,
        help="补充触发后的冷却步数，避免连续高频调用 LLM",
    )
    parser.add_argument(
        "--llm-trigger-mode",
        choices=["off", "hybrid"],
        default="off",
        help="是否启用额外 trigger 触发；off=仅固定时机，hybrid=固定时机+trigger",
    )
    parser.add_argument(
        "--stage-confirmations",
        type=int,
        default=1,
        help="同一 target 连续命中几次后才真正切 stage",
    )
    parser.add_argument(
        "--min-stage-hold-steps",
        type=int,
        default=0,
        help="一次切换后至少维持多少步，避免 stage 抖动",
    )
    parser.add_argument(
        "--initial-stage",
        choices=["balanced", "redistribution", "stabilization"],
        default="balanced",
        help="LLM 组 episode 开始时使用哪套策略",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="批量输出根目录；不传则自动生成到 sources/new_arch/results/.../compare/result/",
    )
    parser.add_argument(
        "--run-balanced-only",
        action="store_true",
        help="只运行纯 balanced 变体，跳过 stage_switched、heuristic_stage_switched 和 llm_stage_switched",
    )
    parser.add_argument(
        "--enable-heuristic",
        action="store_true",
        help="额外运行零 LLM 的 heuristic_stage_switched 对照组",
    )
    parser.add_argument("--heuristic-frequency", type=int, default=250)
    parser.add_argument("--heuristic-step-offset", type=int, default=20)
    return parser.parse_args()


def method_output_dir(root: Path, method_name: str) -> Path:
    return root / method_name


def build_baseline_specs(args: argparse.Namespace) -> list[BaselineMethodSpec]:
    checkpoint_map = {
        "mappo": resolve_checkpoint_dir(args.mappo_baseline_checkpoint),
        "happo": resolve_checkpoint_dir(args.happo_baseline_checkpoint),
        "hasac": resolve_checkpoint_dir(args.hasac_baseline_checkpoint),
    }
    algo_map = {
        "mappo": "mappo",
        "happo": "happo",
        "hasac": "hasac",
    }
    return [
        BaselineMethodSpec(
            name=f"baseline_{variant}",
            algo=algo_map[variant],
            checkpoint=checkpoint_map[variant],
        )
        for variant in args.baseline_variants
    ]


def build_llm_specs(args: argparse.Namespace) -> list[LLMMethodSpec]:
    return [
        LLMMethodSpec(
            name=f"llm_stage_switched__{model}",
            model=model,
            base_url=args.llm_base_url,
        )
        for model in args.llm_models
    ]


def write_single_method_outputs(
    output_dir: Path,
    method_name: str,
    results: list[Any],
    config: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = asdict(summarize_trace(method_name, results))
    summary["config"] = config
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for row in results:
            writer.writerow(asdict(row))


def evaluate_pure_baseline_method(
    args: argparse.Namespace,
    baseline_cfg: dict[str, Any],
    baseline_dir: Path,
) -> list[EpisodeResultWithTrace]:
    env_args = build_env_args(args)
    runner = create_primary_runner(args, baseline_cfg["algo_args"], env_args, baseline_dir)
    results: list[EpisodeResultWithTrace] = []

    try:
        is_on_policy = hasattr(runner, "recurrent_n") and hasattr(runner, "rnn_hidden_size")

        for episode_idx in range(args.episodes):
            obs, _, available_actions = runner.envs.reset()
            if runner.manual_expand_dims:
                obs = np.expand_dims(np.array(obs), axis=0)
                if available_actions is not None:
                    available_actions = np.expand_dims(np.array(available_actions), axis=0)

            if is_on_policy:
                rnn_states = np.zeros(
                    (runner.env_num, runner.num_agents, runner.recurrent_n, runner.rnn_hidden_size),
                    dtype=np.float32,
                )
                masks = np.ones((runner.env_num, runner.num_agents, 1), dtype=np.float32)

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
                actions_collector = []
                for agent_id in range(runner.num_agents):
                    if is_on_policy:
                        action, next_rnn_state = runner.actor[agent_id].act(
                            obs[:, agent_id],
                            rnn_states[:, agent_id],
                            masks[:, agent_id],
                            available_actions[:, agent_id]
                            if available_actions is not None and available_actions[0] is not None
                            else None,
                            deterministic=True,
                        )
                        rnn_states[:, agent_id] = next_rnn_state.detach().cpu().numpy()
                    else:
                        action = runner.actor[agent_id].get_actions(
                            obs[:, agent_id],
                            available_actions[:, agent_id]
                            if available_actions is not None and available_actions[0] is not None
                            else None,
                            stochastic=False,
                        )
                    actions_collector.append(action.detach().cpu().numpy())

                actions = np.array(actions_collector).transpose(1, 0, 2)
                actions = np.clip(actions, -1.0, 1.0)

                if runner.manual_expand_dims:
                    next_obs, _, rewards, dones, _, next_available_actions = runner.envs.step(actions[0])
                    reward_value = float(np.asarray(rewards[0][0]).reshape(-1)[0])
                    done = bool(dones[0])
                    next_obs = np.expand_dims(np.array(next_obs), axis=0)
                    if next_available_actions is not None:
                        next_available_actions = np.expand_dims(np.array(next_available_actions), axis=0)
                else:
                    next_obs, _, rewards, dones, _, next_available_actions = runner.envs.step(actions)
                    reward_value = float(np.asarray(rewards[0][0][0]).reshape(-1)[0])
                    done = bool(dones[0][0])

                obs = next_obs
                available_actions = next_available_actions
                root_env = runner.envs.root_env
                steps_survived = step_idx + 1
                episode_reward += reward_value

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
                    method="balanced",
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
                    llm_switches=0,
                )
            )
    finally:
        runner.close()

    return results


def write_batch_outputs(output_dir: Path, rows: list[BatchSummaryRow]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = output_dir / "batch_summary.json"
    summary_csv = output_dir / "batch_summary.csv"
    summary_md = output_dir / "batch_summary.md"

    summary_json.write_text(
        json.dumps([asdict(row) for row in rows], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))

    md_lines = [
        "# MultiWalker Batch Compare",
        "",
        "| method | family | algo | SR | LTSR | S@500 | S@600 | S@700 | S@800 | A<5@500 | A<5@600 | A<5@700 | A<5@800 | mean reward | mean steps | mean dx | mean max angle | mean llm switches |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            f"| {row.method} | {row.family} | {row.algo} | {row.sr_rate:.3f} | "
            f"{row.ltsr_rate:.3f} | {row.survival_at_500:.3f} | {row.survival_at_600:.3f} | "
            f"{row.survival_at_700:.3f} | {row.survival_at_800:.3f} | "
            f"{row.angle_stable_ratio_at_500_5deg:.3f} | {row.angle_stable_ratio_at_600_5deg:.3f} | "
            f"{row.angle_stable_ratio_at_700_5deg:.3f} | {row.angle_stable_ratio_at_800_5deg:.3f} | "
            f"{row.mean_reward:.3f} | {row.mean_steps:.1f} | "
            f"{row.mean_package_dx:.3f} | {row.mean_max_abs_package_angle_deg:.3f} | "
            f"{row.mean_llm_switches:.3f} |"
        )
    summary_md.write_text("\n".join(md_lines), encoding="utf-8")


def row_from_results(
    method: str,
    family: str,
    algo: str,
    checkpoint: Path,
    llm_model: str,
    llm_base_url: str,
    results: list[Any],
    output_dir: Path,
) -> BatchSummaryRow:
    summary = summarize_trace(method, results)
    return BatchSummaryRow(
        method=method,
        family=family,
        algo=algo,
        checkpoint=str(checkpoint),
        llm_model=llm_model,
        llm_base_url=llm_base_url,
        sr_rate=summary.sr_rate,
        ltsr_rate=summary.ltsr_rate,
        mean_reward=summary.mean_reward,
        mean_steps=summary.mean_steps,
        mean_package_dx=summary.mean_package_dx,
        mean_max_abs_package_angle_deg=summary.mean_max_abs_package_angle_deg,
        survival_at_500=summary.survival_at_500,
        survival_at_600=summary.survival_at_600,
        survival_at_700=summary.survival_at_700,
        survival_at_800=summary.survival_at_800,
        angle_stable_ratio_at_500_5deg=summary.angle_stable_ratio_at_500_5deg,
        angle_stable_ratio_at_600_5deg=summary.angle_stable_ratio_at_600_5deg,
        angle_stable_ratio_at_700_5deg=summary.angle_stable_ratio_at_700_5deg,
        angle_stable_ratio_at_800_5deg=summary.angle_stable_ratio_at_800_5deg,
        mean_llm_switches=mean(getattr(r, "llm_switches", 0) for r in results),
        output_dir=str(output_dir),
    )


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args)
    baseline_specs = build_baseline_specs(args)
    llm_specs = build_llm_specs(args)
    rows: list[BatchSummaryRow] = []

    single_dir = resolve_checkpoint_dir(args.redistribution_checkpoint)
    double_dir = resolve_checkpoint_dir(args.stabilization_checkpoint)
    single_cfg = load_checkpoint_config(single_dir)
    double_cfg = load_checkpoint_config(double_dir)

    mappo_baseline_dir = resolve_checkpoint_dir(args.mappo_baseline_checkpoint)
    mappo_baseline_cfg = load_checkpoint_config(mappo_baseline_dir)

    for spec in baseline_specs:
        spec_args = argparse.Namespace(**vars(args))
        spec_args.algo = spec.algo
        spec_args.balanced_checkpoint = spec.checkpoint
        baseline_cfg = load_checkpoint_config(spec.checkpoint)
        method_name = spec.name
        method_output = method_output_dir(output_dir, method_name)
        results = evaluate_pure_baseline_method(
            spec_args,
            baseline_cfg,
            spec.checkpoint,
        )
        write_single_method_outputs(
            method_output,
            method_name,
            results,
            {
                "algo": spec.algo,
                "balanced_checkpoint": str(spec.checkpoint),
                "pair": args.pair,
                "max_cycles": args.max_cycles,
            },
        )
        rows.append(
            row_from_results(
                method=method_name,
                family="balanced",
                algo=spec.algo,
                checkpoint=spec.checkpoint,
                llm_model="",
                llm_base_url="",
                results=results,
                output_dir=method_output,
            )
        )

    if not args.run_baseline_only:
        stage_args = argparse.Namespace(**vars(args))
        stage_args.algo = "mappo"
        stage_args.balanced_checkpoint = mappo_baseline_dir
        stage_output = method_output_dir(output_dir, "stage_switched")
        stage_results = evaluate_method(
            "stage_switched",
            stage_args,
            mappo_baseline_cfg,
            single_cfg,
            double_cfg,
            mappo_baseline_dir,
            single_dir,
            double_dir,
            output_dir / "_unused_llm_trace_dir",
        )
        write_single_method_outputs(
            stage_output,
            "stage_switched",
            stage_results,
            {
                "algo": "mappo",
                "balanced_checkpoint": str(mappo_baseline_dir),
                "redistribution_checkpoint": str(single_dir),
                "stabilization_checkpoint": str(double_dir),
                "pair": args.pair,
                "max_cycles": args.max_cycles,
                "terrain_roughness": args.terrain_roughness,
            },
        )
        rows.append(
            row_from_results(
                method="stage_switched",
                family="stage_switched",
                algo="mappo",
                checkpoint=mappo_baseline_dir,
                llm_model="",
                llm_base_url="",
                results=stage_results,
                output_dir=stage_output,
            )
        )

        if args.enable_heuristic:
            heuristic_args = argparse.Namespace(**vars(args))
            heuristic_args.algo = "mappo"
            heuristic_args.balanced_checkpoint = mappo_baseline_dir
            heuristic_output = method_output_dir(output_dir, "heuristic_stage_switched")
            heuristic_results = evaluate_heuristic_method(
                heuristic_args,
                mappo_baseline_cfg,
                single_cfg,
                double_cfg,
                mappo_baseline_dir,
                single_dir,
                double_dir,
            )
            write_single_method_outputs(
                heuristic_output,
                "heuristic_stage_switched",
                heuristic_results,
                {
                    "algo": "mappo",
                    "balanced_checkpoint": str(mappo_baseline_dir),
                    "redistribution_checkpoint": str(single_dir),
                    "stabilization_checkpoint": str(double_dir),
                    "pair": args.pair,
                    "max_cycles": args.max_cycles,
                    "terrain_roughness": args.terrain_roughness,
                    "llm_frequency": args.llm_frequency,
                    "llm_trigger_mode": args.llm_trigger_mode,
                },
            )
            rows.append(
                row_from_results(
                    method="heuristic_stage_switched",
                    family="heuristic_stage_switched",
                    algo="mappo",
                    checkpoint=mappo_baseline_dir,
                    llm_model="",
                    llm_base_url="",
                    results=heuristic_results,
                    output_dir=heuristic_output,
                )
            )

        baseline_mappo_args = argparse.Namespace(**vars(args))
        baseline_mappo_args.algo = "mappo"
        baseline_mappo_args.balanced_checkpoint = mappo_baseline_dir
        baseline_mappo_results = evaluate_pure_baseline_method(
            baseline_mappo_args,
            mappo_baseline_cfg,
            mappo_baseline_dir,
        )

        for spec in llm_specs:
            llm_args = argparse.Namespace(**vars(args))
            llm_args.algo = "mappo"
            llm_args.balanced_checkpoint = mappo_baseline_dir
            llm_args.output_dir = method_output_dir(output_dir, spec.name)
            llm_args.llm_model = spec.model
            llm_args.llm_base_url = spec.base_url
            llm_args.stage_switch_llm_model = spec.model
            llm_args.stage_switch_llm_base_url = spec.base_url

            setup_llm_env(spec.model, spec.base_url)
            case_output_dir = llm_args.output_dir
            llm_log_path = case_output_dir / "stage_switch_llm.jsonl"
            llm_trace_dir = case_output_dir / "llm_traces"
            os.environ["STAGE_SWITCH_LLM_LOG_PATH"] = str(llm_log_path)
            os.environ["LLM_TRACE_DIR"] = str(llm_trace_dir)

            llm_results = evaluate_method(
                "llm_stage_switched",
                llm_args,
                mappo_baseline_cfg,
                single_cfg,
                double_cfg,
                mappo_baseline_dir,
                single_dir,
                double_dir,
                llm_trace_dir,
            )
            write_outputs(
                llm_args.output_dir,
                llm_args,
                baseline_mappo_results,
                stage_results,
                llm_results,
            )
            rows.append(
                row_from_results(
                    method=spec.name,
                    family="llm_stage_switched",
                    algo="mappo",
                    checkpoint=mappo_baseline_dir,
                    llm_model=spec.model,
                    llm_base_url=spec.base_url,
                    results=llm_results,
                    output_dir=llm_args.output_dir,
                )
            )

    write_batch_outputs(output_dir, rows)
    print(f"batch outputs: {output_dir}")


if __name__ == "__main__":
    main()
