"""同一 baseline checkpoint 在两个 SUMO 场景上的强度对比。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mmarl.framework.tools.checkpoint_eval import (
    CrossProductEvalConfig,
    CrossProductEvalRunner,
    EnvSpec,
    EvalMode,
    TrainedCheckpointSpec,
)

BASELINE_CHECKPOINT = "/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models"
SURGE_ONLY_MODULE = (
    "sources.new_arch.runs.260714.sumo_fault_baseline."
    "persistent_random_two_lane_surge_3x3"
)
ROTATING_FAULT_MODULE = (
    "sources.new_arch.runs.260714.sumo_fault_baseline."
    "rotating_tls_fault_surge_3x3"
)


@dataclass
class SumoScenarioStrengthCompareConfig(CrossProductEvalConfig):
    """同一 baseline 在两个 SUMO 工况上的交叉评估。"""

    task_name: str = "sumo_scenario_strength_compare"
    envs: list[EnvSpec] = field(
        default_factory=lambda: [
            EnvSpec(
                name="surge_only_rate10",
                module_path=SURGE_ONLY_MODULE,
                default_overrides=[
                    "eval_env_cfg.fault_enabled=false",
                    "eval_env_cfg.continuous_rate=10",
                    "eval_env_cfg.random_seed=1",
                    "eval_env_cfg.sumo_seed=1",
                    "eval_algo_cfg.eval.eval_episodes=10",
                    "eval_algo_cfg.eval.n_eval_rollout_threads=4",
                ],
            ),
            EnvSpec(
                name="rotating_fault_rate15",
                module_path=ROTATING_FAULT_MODULE,
                default_overrides=[
                    "eval_env_cfg.fault_enabled=true",
                    "eval_env_cfg.continuous_rate=15",
                    "eval_env_cfg.random_seed=1",
                    "eval_env_cfg.sumo_seed=1",
                    "eval_env_cfg.fault_start_step=30",
                    "eval_env_cfg.fault_trigger_interval=30",
                    "eval_env_cfg.delay_steps=2",
                    "eval_algo_cfg.eval.eval_episodes=10",
                    "eval_algo_cfg.eval.n_eval_rollout_threads=4",
                ],
            ),
        ]
    )
    checkpoints: list[TrainedCheckpointSpec] = field(
        default_factory=lambda: [
            TrainedCheckpointSpec(
                name="baseline_3x3",
                path=BASELINE_CHECKPOINT,
            )
        ]
    )
    extra_overrides: list[str] = field(default_factory=lambda: ["wandb.enabled=false"])
    parallel: bool = False
    n_threads: int = 4
    eval_mode: EvalMode = EvalMode.EVAL_EVERY


if __name__ == "__main__":
    config = SumoScenarioStrengthCompareConfig()
    task_dir = Path(__file__).parent
    runner = CrossProductEvalRunner(task_base_dir=task_dir)
    runner.run(config)
