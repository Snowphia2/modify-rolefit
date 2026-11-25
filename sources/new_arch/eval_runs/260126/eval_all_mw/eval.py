"""
MultiWalker 全量评估任务

评估所有 MultiWalker 相关 checkpoint 在 transient_continuous_phase2 环境下的表现。
包含所有主线 checkpoint、variable-N、scale-N、no_outage、ablation 等特殊配置。
"""

from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner, EvalMode
from sources.new_arch.eval_runs.checkpoints import (
    # Baseline 系列
    MW_MAPPO_0119_SCALE_N2_BASELINE,
    MW_MAPPO_0119_SCALE_N5_BASELINE,
    MW_MAPPO_0119_SCALE_N6_BASELINE,
    MW_MAPPO_0119_SCALE_N7_BASELINE,
    MW_MAPPO_0119_SCALE_N8_BASELINE,
    MW_MAPPO_0119_SCALE_N9_BASELINE,
    # No Outage Phase（需要特殊 module_path）
    MW_NO_OUTAGE_PHASE_0121,
    # Ablation（需要特殊 module_path）
    MW_ABLATION_PHASE_REWARD_WO_DISTURB_OBS_0114,
)


@dataclass
class EvalAllMwConfig(EvalTaskConfig):
    """MultiWalker 全量评估配置"""

    eval_mode: EvalMode = EvalMode.EVAL_EVERY
    task_name: str = "eval_all_mw"
    # 使用 transient_continuous_phase2 作为基础环境配置
    module_path: str = "sources.new_arch.runs.260107.transient_continuous_phase2.config"

    checkpoints: list = field(
        default_factory=lambda: [
            # # ────────────────────────────────────────────────────────────────
            # # Baseline 系列
            # # ────────────────────────────────────────────────────────────────
            # BASELINE_RUN_FAST,
            # BASELINE_NORMAL,
            # MW_OLD_SWEEP_BEST,
            # MW_OLD_HAPPO_BEST,
            # MW_OLD_HASAC_BEST,
            # CURRICULUM_BASELINE_HAPPO,
            # CURRICULUM_BASELINE_MAPPO,
            # # ────────────────────────────────────────────────────────────────
            # # Transient 系列
            # # ────────────────────────────────────────────────────────────────
            # TRANSIENT_REWARD_BEST,
            # TRANSIENT_CONTINUOUS_ABLATION,
            # PHASE2_20M,
            # # ────────────────────────────────────────────────────────────────
            # # Fixed Hyperparameters 系列
            # # ────────────────────────────────────────────────────────────────
            # FIXED_HYPER_NORMAL_OBS_NORMAL_REWARD,
            # FIXED_HYPER_EXT_OBS_NORMAL_REWARD,
            # FIXED_HYPER_EXT_OBS_PHASE_REWARD,
            # # ────────────────────────────────────────────────────────────────
            # # Split Weight 系列
            # # ────────────────────────────────────────────────────────────────
            # SPLIT_WEIGHT_CURRICULUM,
            # SPLIT_WEIGHT_CURRICULUM_OUTAGE,
            # # ────────────────────────────────────────────────────────────────
            # # ADV_MARL 系列
            # # ────────────────────────────────────────────────────────────────
            # MW_ADV_MARL,
            # MW_ADV_MARL_BASELINE_0113,
            # # ────────────────────────────────────────────────────────────────
            # # 其他主线 checkpoint
            # # ────────────────────────────────────────────────────────────────
            # MW_SPLIT_OUTAGE_CURRICULUM_HAPPO_0114,
            # MW_HAPPO_FALL_0,
            # # ────────────────────────────────────────────────────────────────
            # # Variable N Curriculum 系列（使用各自的 module_path）
            # # ────────────────────────────────────────────────────────────────
            # MW_VARIABLE_N_CURRICULUM_0116_N2,
            # MW_VARIABLE_N_CURRICULUM_0116_N5,
            # MW_VARIABLE_N_CURRICULUM_0116_N6,
            # MW_VARIABLE_N_CURRICULUM_0116_N7,
            # MW_VARIABLE_N_CURRICULUM_0116_N8,
            # MW_VARIABLE_N_CURRICULUM_0116_N9,
            # ────────────────────────────────────────────────────────────────
            # Scale-N Baseline 系列（使用各自的 module_path）
            # ────────────────────────────────────────────────────────────────
            MW_MAPPO_0119_SCALE_N2_BASELINE,
            MW_MAPPO_0119_SCALE_N5_BASELINE,
            MW_MAPPO_0119_SCALE_N6_BASELINE,
            MW_MAPPO_0119_SCALE_N7_BASELINE,
            MW_MAPPO_0119_SCALE_N8_BASELINE,
            MW_MAPPO_0119_SCALE_N9_BASELINE,
            # ────────────────────────────────────────────────────────────────
            # No Outage Phase（使用各自的 module_path）
            # ────────────────────────────────────────────────────────────────
            MW_NO_OUTAGE_PHASE_0121,
            # ────────────────────────────────────────────────────────────────
            # Ablation（使用各自的 module_path）
            # ────────────────────────────────────────────────────────────────
            MW_ABLATION_PHASE_REWARD_WO_DISTURB_OBS_0114,
        ]
    )

    # 额外的覆盖配置（参考 terrain_comparison/eval.py）
    extra_overrides: list[str] = field(
        default_factory=lambda: [
            "eval_algo_cfg.eval.eval_episodes=5",
            "eval_algo_cfg.eval.n_eval_rollout_threads=10",
        ]
    )

    parallel: bool = True
    n_threads: int = 13


if __name__ == "__main__":
    from pathlib import Path

    config = EvalAllMwConfig()
    # 使用任务目录路径（脚本所在目录）
    task_dir = Path(__file__).parent
    runner = EvalRunner(task_base_dir=task_dir)
    runner.run(config)
