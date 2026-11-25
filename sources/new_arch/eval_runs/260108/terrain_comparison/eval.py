"""
地形对比评估任务

对比不同 checkpoint 在不同地形粗糙度下的表现。
"""

from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner, EvalMode
from sources.new_arch.eval_runs.checkpoints import (
    BASELINE_NORMAL,
    CURRICULUM_BASELINE_HAPPO,
    CURRICULUM_BASELINE_MAPPO,
    SPLIT_WEIGHT_CURRICULUM,
    SPLIT_WEIGHT_CURRICULUM_OUTAGE,
    PHASE2_20M,
    MW_ADV_MARL_BASELINE_0113,
    TRANSIENT_REWARD_BEST,
    TRANSIENT_CONTINUOUS_ABLATION,
    MW_OLD_SWEEP_BEST,
    MW_OLD_HAPPO_BEST,
    MW_ADV_MARL,
    FIXED_HYPER_NORMAL_OBS_NORMAL_REWARD,
    FIXED_HYPER_EXT_OBS_NORMAL_REWARD,
    FIXED_HYPER_EXT_OBS_PHASE_REWARD,
    MW_OLD_HASAC_BEST,
    MW_SPLIT_OUTAGE_CURRICULUM_HAPPO_0114,
    MW_ABLATION_PHASE_REWARD_WO_DISTURB_OBS_0114,
)


@dataclass
class TerrainComparisonConfig(EvalTaskConfig):
    eval_mode: EvalMode = EvalMode.EVAL_EVERY
    task_name: str = "terrain_comparison"
    module_path: str = "sources.new_arch.runs.260107.transient_continuous_phase2.config"
    checkpoints: list = field(
        default_factory=lambda: [
            BASELINE_NORMAL,
            CURRICULUM_BASELINE_HAPPO,
            CURRICULUM_BASELINE_MAPPO,
            MW_ADV_MARL_BASELINE_0113,
            SPLIT_WEIGHT_CURRICULUM,
            SPLIT_WEIGHT_CURRICULUM_OUTAGE,
            PHASE2_20M,
            TRANSIENT_REWARD_BEST,
            TRANSIENT_CONTINUOUS_ABLATION,
            MW_OLD_SWEEP_BEST,
            MW_OLD_HAPPO_BEST,
            MW_ADV_MARL,
            FIXED_HYPER_NORMAL_OBS_NORMAL_REWARD,
            FIXED_HYPER_EXT_OBS_NORMAL_REWARD,
            FIXED_HYPER_EXT_OBS_PHASE_REWARD,
            MW_ABLATION_PHASE_REWARD_WO_DISTURB_OBS_0114,
            MW_OLD_HASAC_BEST,
            MW_SPLIT_OUTAGE_CURRICULUM_HAPPO_0114,
        ]
    )
    extra_overrides: list[str] = field(
        default_factory=lambda: [
            "eval_algo_cfg.eval.eval_episodes=5",
            "eval_algo_cfg.eval.n_eval_rollout_threads=13",
        ]  # "eval_env_cfg.terrain_roughness=0"
    )
    parallel: bool = True
    n_threads: int = 13


if __name__ == "__main__":
    from pathlib import Path

    config = TerrainComparisonConfig()
    # 使用任务目录路径（脚本所在目录）
    task_dir = Path(__file__).parent
    runner = EvalRunner(task_base_dir=task_dir)
    runner.run(config)
