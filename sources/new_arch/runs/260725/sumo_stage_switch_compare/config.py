"""SUMO 3x3 三阶段策略与 LLM stage-switch compare 的可编辑运行配置。

运行：
    uv run python sources/new_arch/runs/260725/sumo_stage_switch_compare/config.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[5]
RUNNER_MODULE = "scripts.sumo.sumo_llm_stage_switched_compare_runner"
CONSENSUS_RUNNER_MODULE = "scripts.sumo.sumo_llm_consensus_stage_switched_rollout"

BALANCED_CHECKPOINT = REPO_ROOT / "mmarl_models/sumo_variant_3x3_baseline/models"
REDISTRIBUTION_STAGE_CHECKPOINT = (
    REPO_ROOT / "sources/new_arch/results/260715/2356/23-774-sumo/train/result/models"
)
STABILIZATION_STAGE_CHECKPOINT = (
    REPO_ROOT / "sources/new_arch/results/260717/1357/49-168-sumo/train/result/models"
)
HAPPO_BASELINE_CHECKPOINT = (
    REPO_ROOT / "sources/new_arch/results/260723/1538/45-970-sumo/train/result/models"
)


def as_cli_values(values: str | tuple[str, ...]) -> list[str]:
    """允许在配置中填写一个或多个静态方法 / LLM 模型。"""
    return [values] if isinstance(values, str) else list(values)


@dataclass(frozen=True)
class CompareConfig:
    # 评测规模。SUMO 每次 reset 会递增 seed，因此 episodes 是不同流量回放。
    episodes: int = 1
    seed: int = 1

    # 纳入比较的方法。可选静态策略：balanced、redistribution、stabilization、happo。
    #static_variants: str | tuple[str, ...] = ("balanced", "happo")
    static_variants: str | tuple[str, ...] = "balanced"
    llm_models: str | tuple[str, ...] = "claude-sonnet-5"
    """
    llm_models: str | tuple[str, ...] = (
        "gpt-5.6-sol",
        "DeepSeek-V4-Pro",
        "claude-sonnet-5",
        "claude-opus-4-8",
    )
    """
    llm_base_url: str = "https://api.gpt.ge/v1"
    skip_stage_switched: bool = False
    include_without_role_llm: bool = False
    include_without_stage_switch_llm: bool = False
    # 无 LLM 队列规则基线；启用后按实时入向队列切换三套策略。
    include_heuristic_stage_switch: bool = False
    emergency_queue_threshold: float = 0.50
    heuristic_frequency: int = 50
    heuristic_step_offset: int = 20

    # 四套 checkpoint；redistribution / stabilization 仅在人工或 LLM stage-switch 时使用。
    balanced_checkpoint: Path = BALANCED_CHECKPOINT
    redistribution_checkpoint: Path = REDISTRIBUTION_STAGE_CHECKPOINT
    stabilization_checkpoint: Path = STABILIZATION_STAGE_CHECKPOINT
    happo_baseline_checkpoint: Path = HAPPO_BASELINE_CHECKPOINT

    # 完整三阶段工况：normal -> surge -> surge+delay -> surge 恢复。
    max_cycles: int = 500
    normal_end: int = 100
    surge_start: int = 100
    delay_start: int = 250
    delay_end: int = 400
    continuous_rate: float = 10.0
    delay_steps: int = 2
    fault_trigger_interval: int = 15
    faulty_ts_candidates: str = "0,1,2,3,6,7,8"

    # LLM 角色识别与 stage 决策节奏。
    llm_frequency: int = 50
    llm_step_offset: int = 20
    stage_selector_mode: str = "llm"
    min_stage_hold_steps: int = 0
    initial_stage: str = "balanced"

    # 独立节点提案 -> 多数投票的共识基线；默认不额外运行。
    enable_consensus_scheduler: bool = False
    consensus_llm_model: str | None = None

    # 两项百分比指标。
    # 成功 episode：峰值等待 >= congested_waiting_time_threshold 的车辆数
    # 不超过 success_max_congested_vehicles。
    congested_waiting_time_threshold: float = 500.0
    success_max_congested_vehicles: int = 3
    # 低等待车辆：该车辆在整个 episode 中的峰值等待低于此值。
    vehicle_waiting_time_threshold: float = 500.0

    output_root: Path = REPO_ROOT / "outputs/sumo_stage_switch_compare"

    def resolve_output_dir(self) -> Path:
        stamp = datetime.now().strftime("%y%m%d-%H%M%S")
        return self.output_root / stamp

    def to_runner_args(self, output_dir: Path) -> list[str]:
        return [
            "-m",
            RUNNER_MODULE,
            "--episodes",
            str(self.episodes),
            "--seed",
            str(self.seed),
            "--static-variants",
            *as_cli_values(self.static_variants),
            "--llm-models",
            *as_cli_values(self.llm_models),
            "--llm-base-url",
            self.llm_base_url,
            "--balanced-checkpoint",
            str(self.balanced_checkpoint),
            "--redistribution-checkpoint",
            str(self.redistribution_checkpoint),
            "--stabilization-checkpoint",
            str(self.stabilization_checkpoint),
            "--happo-balanced-checkpoint",
            str(self.happo_baseline_checkpoint),
            "--max-cycles",
            str(self.max_cycles),
            "--normal-end",
            str(self.normal_end),
            "--surge-start",
            str(self.surge_start),
            "--delay-start",
            str(self.delay_start),
            "--delay-end",
            str(self.delay_end),
            "--continuous-rate",
            str(self.continuous_rate),
            "--delay-steps",
            str(self.delay_steps),
            "--fault-trigger-interval",
            str(self.fault_trigger_interval),
            "--faulty-ts-candidates",
            self.faulty_ts_candidates,
            "--llm-frequency",
            str(self.llm_frequency),
            "--llm-step-offset",
            str(self.llm_step_offset),
            "--emergency-queue-threshold",
            str(self.emergency_queue_threshold),
            "--heuristic-frequency",
            str(self.heuristic_frequency),
            "--heuristic-step-offset",
            str(self.heuristic_step_offset),
            "--stage-selector-mode",
            self.stage_selector_mode,
            "--min-stage-hold-steps",
            str(self.min_stage_hold_steps),
            "--initial-stage",
            self.initial_stage,
            "--congested-waiting-time-threshold",
            str(self.congested_waiting_time_threshold),
            "--success-max-congested-vehicles",
            str(self.success_max_congested_vehicles),
            "--vehicle-waiting-time-threshold",
            str(self.vehicle_waiting_time_threshold),
            *(["--skip-stage-switched"] if self.skip_stage_switched else []),
            *(
                ["--include-heuristic-stage-switch"]
                if self.include_heuristic_stage_switch
                else []
            ),
            *(["--include-without-role-llm"] if self.include_without_role_llm else []),
            *(
                ["--include-without-stage-switch-llm"]
                if self.include_without_stage_switch_llm
                else []
            ),
            "--output-dir",
            str(output_dir),
        ]


    def to_consensus_runner_args(self, output_dir: Path) -> list[str]:
        """构造独立 SUMO 节点共识 rollout 参数。"""
        models = as_cli_values(self.llm_models)
        model = self.consensus_llm_model or models[0]
        return [
            "-m",
            CONSENSUS_RUNNER_MODULE,
            "--episodes",
            str(self.episodes),
            "--seed",
            str(self.seed),
            "--balanced-checkpoint",
            str(self.balanced_checkpoint),
            "--redistribution-checkpoint",
            str(self.redistribution_checkpoint),
            "--stabilization-checkpoint",
            str(self.stabilization_checkpoint),
            "--max-cycles",
            str(self.max_cycles),
            "--normal-end",
            str(self.normal_end),
            "--surge-start",
            str(self.surge_start),
            "--delay-start",
            str(self.delay_start),
            "--delay-end",
            str(self.delay_end),
            "--continuous-rate",
            str(self.continuous_rate),
            "--delay-steps",
            str(self.delay_steps),
            "--fault-trigger-interval",
            str(self.fault_trigger_interval),
            "--faulty-ts-candidates",
            self.faulty_ts_candidates,
            "--llm-model",
            model,
            "--llm-base-url",
            self.llm_base_url,
            "--llm-frequency",
            str(self.llm_frequency),
            "--llm-step-offset",
            str(self.llm_step_offset),
            "--min-stage-hold-steps",
            str(self.min_stage_hold_steps),
            "--initial-stage",
            self.initial_stage,
            "--output-dir",
            str(output_dir / f"llm_consensus__{model}"),
        ]


def parse_args() -> argparse.Namespace:
    """解析仅用于本次 compare 的扰动参数覆写。"""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="覆写每种方法的评测 episode 数；省略时使用 CompareConfig 中的值",
    )
    parser.add_argument(
        "--continuous-rate",
        type=float,
        default=None,
        help="覆写持续加车强度；省略时使用 CompareConfig 中的值",
    )
    parser.add_argument(
        "--fault-trigger-interval",
        type=int,
        default=None,
        help="覆写故障触发间隔；省略时使用 CompareConfig 中的值",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CompareConfig()
    if args.episodes is not None:
        config = replace(config, episodes=args.episodes)
    if args.continuous_rate is not None:
        config = replace(config, continuous_rate=args.continuous_rate)
    if args.fault_trigger_interval is not None:
        config = replace(config, fault_trigger_interval=args.fault_trigger_interval)
    output_dir = config.resolve_output_dir()
    subprocess.run([sys.executable, *config.to_runner_args(output_dir)], check=True)
    if config.enable_consensus_scheduler:
        subprocess.run(
            [sys.executable, *config.to_consensus_runner_args(output_dir)],
            check=True,
        )


if __name__ == "__main__":
    main()
