"""SUMO 轻中度故障场景下 baseline 与故障续训模型的对比评测。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

from mmarl.framework.tools.checkpoint_eval import (
    EvalMode,
    EvalRunner,
    EvalTaskConfig,
    TrainedCheckpointSpec,
)

BASELINE_CHECKPOINT = "/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models"
TRAINED_CHECKPOINT_500K = (
    "/root/2512-mmarl/sources/new_arch/results/260715/2355/05-983-sumo/train/result/models"
)
TRAINED_CHECKPOINT_1M = (
    "/root/2512-mmarl/sources/new_arch/results/260715/2356/23-774-sumo/train/result/models"
)
TRAINED_CHECKPOINT_2M = (
    "/root/2512-mmarl/sources/new_arch/results/260715/2304/59-571-sumo/train/result/models"
)
SCENARIO_MODULE = (
    "sources.new_arch.runs.260714.sumo_fault_baseline."
    "persistent_random_two_lane_surge_3x3"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SUMO 轻中度故障场景 compare：baseline vs fault-trained"
    )
    parser.add_argument(
        "--baseline-checkpoint",
        type=str,
        default=BASELINE_CHECKPOINT,
        help="baseline checkpoint 路径（models 目录）",
    )
    parser.add_argument(
        "--trained-checkpoint",
        type=str,
        default=TRAINED_CHECKPOINT_1M,
        help="故障场景续训模型 checkpoint 路径（models 目录）",
    )
    parser.add_argument(
        "--baseline-label",
        type=str,
        default="baseline_3x3",
        help="baseline 在 summary.csv 里的列名",
    )
    parser.add_argument(
        "--trained-label",
        type=str,
        default="fault_train_1m",
        help="训练模型在 summary.csv 里的列名",
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default="sumo_fault_light_compare",
        help="compare 任务名，会写入输出目录名",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=10,
        help="每个 checkpoint 的评估 episode 数",
    )
    parser.add_argument(
        "--n-eval-rollout-threads",
        type=int,
        default=4,
        help="每个 checkpoint 的评估并行线程数",
    )
    parser.add_argument(
        "--continuous-rate",
        type=float,
        default=1.0,
        help="轻中度场景持续加车速率，默认 1",
    )
    parser.add_argument(
        "--fault-enabled",
        type=str,
        default="true",
        help="是否启用单路口故障，传 true/false",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=1,
        help="playbook 随机种子，固定后两组模型评估故障路口序列一致",
    )
    parser.add_argument(
        "--sumo-seed",
        type=str,
        default="1",
        help="SUMO 随机种子，默认固定为 1 以保证两组模型流量一致",
    )
    parser.add_argument(
        "--faulty-ts",
        type=str,
        default="",
        help="固定故障路口 ts_id；不传则沿用场景内随机候选",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        default=True,
        help="并行执行两个 checkpoint 的评估",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="串行执行，便于单卡或调试",
    )
    parser.add_argument(
        "--eval-mode",
        choices=[mode.value for mode in EvalMode],
        default=EvalMode.EVAL_EVERY.value,
        help="默认用 EVAL_EVERY，便于 EvalRunner 自动汇总 metrics",
    )
    return parser.parse_args()


@dataclass
class SumoFaultLightCompareConfig(EvalTaskConfig):
    """SUMO 轻中度故障场景 compare 配置。"""

    task_name: str = "sumo_fault_light_compare"
    module_path: str = SCENARIO_MODULE
    checkpoints: list[TrainedCheckpointSpec] = field(default_factory=list)
    extra_overrides: list[str] = field(default_factory=list)
    parallel: bool = True
    n_threads: int = 4
    eval_mode: EvalMode = EvalMode.EVAL_EVERY


def build_config(args: argparse.Namespace) -> SumoFaultLightCompareConfig:
    parallel = args.parallel and not args.sequential
    eval_mode = EvalMode(args.eval_mode)
    checkpoints = [
        TrainedCheckpointSpec(
            name=args.baseline_label,
            path=args.baseline_checkpoint,
        ),
        TrainedCheckpointSpec(
            name=args.trained_label,
            path=args.trained_checkpoint,
        ),
    ]
    fault_enabled = str(args.fault_enabled).lower() in {"1", "true", "yes", "y", "on"}
    extra_overrides = [
        "wandb.enabled=false",
        f"eval_env_cfg.continuous_rate={args.continuous_rate}",
        f"eval_env_cfg.fault_enabled={str(fault_enabled).lower()}",
        f"eval_env_cfg.random_seed={args.random_seed}",
        f"eval_env_cfg.sumo_seed={args.sumo_seed}",
        f"eval_algo_cfg.eval.eval_episodes={args.eval_episodes}",
        f"eval_algo_cfg.eval.n_eval_rollout_threads={args.n_eval_rollout_threads}",
    ]
    if args.faulty_ts:
        extra_overrides.append(
            f"eval_env_cfg.faulty_ts_candidates=[{args.faulty_ts}]"
        )
    return SumoFaultLightCompareConfig(
        task_name=args.task_name,
        checkpoints=checkpoints,
        extra_overrides=extra_overrides,
        parallel=parallel,
        n_threads=args.n_eval_rollout_threads,
        eval_mode=eval_mode,
    )


def main() -> None:
    args = parse_args()
    config = build_config(args)
    task_dir = Path(__file__).parent
    runner = EvalRunner(task_base_dir=task_dir)
    runner.run(config)


if __name__ == "__main__":
    main()
