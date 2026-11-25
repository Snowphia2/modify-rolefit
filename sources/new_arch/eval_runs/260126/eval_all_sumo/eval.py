"""
SUMO 全量评估任务

评估所有 SUMO 相关 checkpoint 在 sumo_curriculum 环境下的表现。
包含所有 baseline、curriculum、ablation、variant 等系列。
使用分 rank 的 Surge + LaneClose 网格测试 Playbook（eval_playbook_specs）：
- 5 个流量激增强度（20-100 等步长）
- 4 个车道关闭（A0B0_1, A1B1_1, A2B2_1, A3B3_1）
- 双窗口扰动（200-700, 1200-1700）
"""

from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner
from sources.new_arch.eval_runs.checkpoints import (
    # Baseline 系列
    SUMO_BASELINE_RAW,
    SUMO_BASELINE_RAW_HAPPO,
    SUMO_BASELINE_RAW_HASAC,
    # Curriculum 系列 (0115/2213)
    SUMO_CURRICULUM_0115_HASAC,
    # Curriculum 系列 (0116/1518)
    SUMO_CURRICULUM_0116_MAPPO,
    SUMO_CURRICULUM_0116_HAPPO,
    SUMO_CURRICULUM_0116_ADV_MARL,
    SUMO_CURRICULUM_0116_PHASE_REWARD,
    SUMO_PHASE_0116_SWEEP_BEST,
    # Multi-Scale Variant 系列 (0119)
    SUMO_VARIANT_2X2_0119,
    SUMO_VARIANT_2X2_BASELINE_0119,
    SUMO_VARIANT_3X3_0119,
    SUMO_VARIANT_3X3_BASELINE_0119,
    # Ablation 系列（需要特殊 module_path）
    SUMO_CURRICULUM_ABLATION_0116_WO_PHASE,
    SUMO_CURRICULUM_ABLATION_0116_WO_DISTURB,
)


@dataclass
class EvalAllSumoConfig(EvalTaskConfig):
    """SUMO 全量评估配置"""

    task_name: str = "eval_all_sumo"
    # 使用 sumo_curriculum.config_phase 作为基础环境配置
    # 这样我们可以使用 eval_playbook_specs 中的分 rank 网格测试
    # eval_playbook_specs 会自动应用到评估环境
    module_path: str = "sources.new_arch.runs.260114.sumo_curriculum.config_phase"

    checkpoints: list = field(
        default_factory=lambda: [
            # ────────────────────────────────────────────────────────────────
            # Baseline 系列
            # ────────────────────────────────────────────────────────────────
            SUMO_BASELINE_RAW,
            SUMO_BASELINE_RAW_HAPPO,
            SUMO_BASELINE_RAW_HASAC,
            # ────────────────────────────────────────────────────────────────
            # Curriculum 系列 (0115/2213)
            # ────────────────────────────────────────────────────────────────
            SUMO_CURRICULUM_0115_HASAC,
            # ────────────────────────────────────────────────────────────────
            # Curriculum 系列 (0116/1518)
            # ────────────────────────────────────────────────────────────────
            SUMO_CURRICULUM_0116_MAPPO,
            SUMO_CURRICULUM_0116_HAPPO,
            SUMO_CURRICULUM_0116_ADV_MARL,
            SUMO_CURRICULUM_0116_PHASE_REWARD,
            SUMO_PHASE_0116_SWEEP_BEST,
            # ────────────────────────────────────────────────────────────────
            # Multi-Scale Variant 系列 (0119)
            # ────────────────────────────────────────────────────────────────
            SUMO_VARIANT_2X2_0119,
            SUMO_VARIANT_2X2_BASELINE_0119,
            SUMO_VARIANT_3X3_0119,
            SUMO_VARIANT_3X3_BASELINE_0119,
            # ────────────────────────────────────────────────────────────────
            # Ablation 系列（使用各自的 module_path）
            # ────────────────────────────────────────────────────────────────
            SUMO_CURRICULUM_ABLATION_0116_WO_PHASE,
            SUMO_CURRICULUM_ABLATION_0116_WO_DISTURB,
        ]
    )

    # 额外的覆盖配置（参考 sumo_baseline/eval.py）
    extra_overrides: list[str] = field(
        default_factory=lambda: [
            # 设置评估参数
            # eval_episodes 应该足够覆盖所有 rank 组合（5 个 Surge + 4 个 LaneClose = 9 组）
            # 每个 rank 会分配到不同的参数组合，所以需要足够的 episodes 来测试所有组合
            "eval_algo_cfg.eval.eval_episodes=10",  # 评估 10 个 episodes（覆盖所有参数组合）
            "eval_algo_cfg.eval.n_eval_rollout_threads=9",  # 9 个并行线程
            # eval_playbook_specs 会自动从 SumoCurriculumEvalEnvConfig 中读取
            # 无需手动覆盖，框架会自动应用分 rank 网格测试
        ]
    )

    parallel: bool = True
    n_threads: int = 9


if __name__ == "__main__":
    from pathlib import Path

    config = EvalAllSumoConfig()
    # 使用任务目录路径（脚本所在目录）
    task_dir = Path(__file__).parent
    runner = EvalRunner(task_base_dir=task_dir)
    runner.run(config)
