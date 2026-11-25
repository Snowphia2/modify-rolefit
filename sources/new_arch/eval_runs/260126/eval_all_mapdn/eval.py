"""
MAPDN 全量评估任务

评估所有 MAPDN 相关 checkpoint 在 mapdn_transient_curriculum 环境下的表现。
包含所有 baseline、transient、curriculum、ablation、multi-scale 等系列。
"""

from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner
from sources.new_arch.eval_runs.checkpoints import (
    # Baseline 系列
    MAPDN_MULTI_SCALE_CASE141_0119,
    MAPDN_MULTI_SCALE_CASE141_BASELINE_0119,
    MAPDN_MULTI_SCALE_CASE322_0119,
    MAPDN_MULTI_SCALE_CASE322_BASELINE_0119,
    # Ablation 系列（需要特殊 module_path）
    MAPDN_CURRICULUM_ABLATION_0116_WO_PHASE,
    MAPDN_CURRICULUM_ABLATION_0116_WO_TRANSIENT_OBS,
)


@dataclass
class EvalAllMapdnConfig(EvalTaskConfig):
    """MAPDN 全量评估配置"""

    task_name: str = "eval_all_mapdn"
    # 使用 mapdn_transient_curriculum.config_phase 作为基础环境配置
    # 该配置支持 16 组混合参数网格测试（10 个 load_add + 6 个 outage）
    module_path: str = (
        "sources.new_arch.runs.260113.mapdn_transient_curriculum.config_phase"
    )

    checkpoints: list = field(
        default_factory=lambda: [
            # # ────────────────────────────────────────────────────────────────
            # # Baseline 系列
            # # ────────────────────────────────────────────────────────────────
            # MAPDN_BASELINE_RAW,
            # MAPDN_BASELINE_RAW_HAPPO,
            # MAPDN_BASELINE_RAW_HASAC,
            # MAPDN_PHASE_REWARD,
            # # ────────────────────────────────────────────────────────────────
            # # Transient 1M 系列 (0113)
            # # ────────────────────────────────────────────────────────────────
            # MAPDN_TRANSIENT_1M_MAPPO_BASELINE,
            # MAPDN_TRANSIENT_1M_HAPPO_BASELINE,
            # MAPDN_TRANSIENT_1M_ADV_MARL_BASELINE,
            # MAPDN_TRANSIENT_1M_PHASE,
            # # ────────────────────────────────────────────────────────────────
            # # Transient 1M 系列 (0114)
            # # ────────────────────────────────────────────────────────────────
            # MAPDN_TRAN_1M_0114_MAPPO,
            # MAPDN_TRAN_1M_0114_HAPPO,
            # MAPDN_TRAN_1M_0114_HASAC,
            # MAPDN_TRAN_1M_0114_ADV_MARL,
            # MAPDN_TRAN_1M_0114_MADDPG,
            # MAPDN_TRAN_1M_0114_PHASE,
            # # ────────────────────────────────────────────────────────────────
            # # Curriculum 系列 (0114/1304)
            # # ────────────────────────────────────────────────────────────────
            # MAPDN_CURRICULUM_0114_MAPPO,
            # MAPDN_CURRICULUM_0114_HAPPO,
            # MAPDN_CURRICULUM_0114_HASAC,
            # MAPDN_CURRICULUM_0114_ADV_MARL,
            # MAPDN_CURRICULUM_0114_STAB,
            # MAPDN_CURRICULUM_0114_MADDPG,
            # # ────────────────────────────────────────────────────────────────
            # # Curriculum 系列 (0115/1808)
            # # ────────────────────────────────────────────────────────────────
            # MAPDN_CURRICULUM_0115_MAPPO,
            # MAPDN_CURRICULUM_0115_HAPPO,
            # MAPDN_CURRICULUM_0115_HASAC,
            # MAPDN_CURRICULUM_0115_ADV_MARL,
            # MAPDN_CURRICULUM_0115_STAB,
            # MAPDN_CURRICULUM_0115_MADDPG,
            # # ────────────────────────────────────────────────────────────────
            # # Transient Curriculum 系列 (0118/2031)
            # # ────────────────────────────────────────────────────────────────
            # MAPDN_CURR_BASELINE_MAPPO_0118,
            # MAPDN_CURR_BASELINE_HAPPO_0118,
            # MAPDN_CURR_BASELINE_HASAC_0118,
            # MAPDN_CURR_BASELINE_ADV_MARL_0118,
            # MAPDN_CURR_PHASE_0118,
            # ────────────────────────────────────────────────────────────────
            # Multi-Scale Variant 系列 (0119)
            # ────────────────────────────────────────────────────────────────
            MAPDN_MULTI_SCALE_CASE141_0119,
            MAPDN_MULTI_SCALE_CASE141_BASELINE_0119,
            MAPDN_MULTI_SCALE_CASE322_0119,
            MAPDN_MULTI_SCALE_CASE322_BASELINE_0119,
            # ────────────────────────────────────────────────────────────────
            # Ablation 系列（使用各自的 module_path）
            # ────────────────────────────────────────────────────────────────
            MAPDN_CURRICULUM_ABLATION_0116_WO_PHASE,
            MAPDN_CURRICULUM_ABLATION_0116_WO_TRANSIENT_OBS,
        ]
    )

    # 额外的覆盖配置（参考 mapdn_baseline/eval.py）
    extra_overrides: list[str] = field(
        default_factory=lambda: [
            # 设置评估参数
            "eval_algo_cfg.eval.eval_episodes=10",  # 评估 10 个 episodes
            "eval_algo_cfg.eval.n_eval_rollout_threads=16",  # 16 个并行线程
            # 确保使用正确的评估场景（如果需要）
            # "env_cfg.scenario=case33_3min_final",
        ]
    )

    parallel: bool = True
    n_threads: int = 16


if __name__ == "__main__":
    from pathlib import Path

    config = EvalAllMapdnConfig()
    # 使用任务目录路径（脚本所在目录）
    task_dir = Path(__file__).parent
    runner = EvalRunner(task_base_dir=task_dir)
    runner.run(config)
