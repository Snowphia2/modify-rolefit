"""
MAPDN Baseline 评估任务

评估 MAPDN 原始 Baseline 在 MAPDN Transient 环境下的表现。
由于这是原始 MAPDN 训练的模型，我们需要禁用暂态特有的奖励和扩展观测（已在 Checkpoint overrides 中配置）。
这里使用 mapdn_transient 环境配置作为运行基底。
"""

from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner
from sources.new_arch.eval_runs.checkpoints import (
    MAPDN_CURR_PHASE_0118,
    MAPDN_CURR_BASELINE_MAPPO_0118,
    MAPDN_CURR_BASELINE_HAPPO_0118,
    MAPDN_CURR_BASELINE_HASAC_0118,
    MAPDN_CURR_BASELINE_ADV_MARL_0118,
)


@dataclass
class MapdnBaselineEvalConfig(EvalTaskConfig):
    """MAPDN Baseline 评估配置"""

    task_name: str = "mapdn_baseline_eval"

    # 使用 mapdn_transient_curriculum 环境配置作为基础
    # 该配置支持 16 组混合参数网格测试（10 个 load_add + 6 个 outage）
    # 并通过 checkpoint 的 overrides 禁用不需要的特性
    module_path: str = (
        "sources.new_arch.runs.260113.mapdn_transient_curriculum.config_phase"
    )

    checkpoints: list = field(
        default_factory=lambda: [
            # MAPDN_BASELINE_RAW,
            # MAPDN_BASELINE_RAW_HAPPO,
            # MAPDN_BASELINE_RAW_HASAC,
            # MAPDN_PHASE_REWARD,
            MAPDN_CURR_PHASE_0118,
            MAPDN_CURR_BASELINE_MAPPO_0118,
            MAPDN_CURR_BASELINE_HAPPO_0118,
            MAPDN_CURR_BASELINE_HASAC_0118,
            MAPDN_CURR_BASELINE_ADV_MARL_0118,
            # MAPDN Transient 1M 系列 (0113)
            # MAPDN_TRANSIENT_1M_PHASE,
            # MAPDN_TRANSIENT_1M_MAPPO_BASELINE,
            # MAPDN_TRANSIENT_1M_HAPPO_BASELINE,
            # MAPDN_TRANSIENT_1M_ADV_MARL_BASELINE,
            # MAPDN Transient 1M 系列 (0114)
            # MAPDN_TRAN_1M_0114_HASAC,
            # MAPDN_TRAN_1M_0114_HAPPO,
            # MAPDN_TRAN_1M_0114_ADV_MARL,
            # MAPDN_TRAN_1M_0114_MADDPG,
            # MAPDN_TRAN_1M_0114_MAPPO,
            # MAPDN_TRAN_1M_0114_PHASE,
            # MAPDN Curriculum 系列 (0114/1304)
            # MAPDN_CURRICULUM_0114_HAPPO,
            # MAPDN_CURRICULUM_0114_MAPPO,
            # MAPDN_CURRICULUM_0114_HASAC,
            # MAPDN_CURRICULUM_0114_ADV_MARL,
            # MAPDN_CURRICULUM_0114_MADDPG,
            # MAPDN_CURRICULUM_0114_STAB,
            # MAPDN Curriculum 系列 (0115/1808)
            # MAPDN_CURRICULUM_0115_STAB,
            # MAPDN_CURRICULUM_0115_HAPPO,
            # MAPDN_CURRICULUM_0115_MAPPO,
            # MAPDN_CURRICULUM_0115_HASAC,
            # MAPDN_CURRICULUM_0115_ADV_MARL,
            # MAPDN_CURRICULUM_0115_MADDPG,
            # MAPDN Curriculum Ablation 系列 (0116/1708)
            # MAPDN_CURRICULUM_ABLATION_0116_WO_PHASE,
            # MAPDN_CURRICULUM_ABLATION_0116_WO_TRANSIENT_OBS,
        ]
    )

    # 额外的覆盖配置
    extra_overrides: list[str] = field(
        default_factory=lambda: [
            # 设置评估参数
            "eval_algo_cfg.eval.eval_episodes=10",  # 评估 32 个 episodes
            "eval_algo_cfg.eval.n_eval_rollout_threads=16",  # 8 个并行线程
            # 确保使用正确的评估场景（如果需要）
            # "env_cfg.scenario=case33_3min_final",
        ]
    )

    parallel: bool = True
    n_threads: int = 16


if __name__ == "__main__":
    from pathlib import Path

    config = MapdnBaselineEvalConfig()
    # 使用任务目录路径（脚本所在目录）
    task_dir = Path(__file__).parent
    runner = EvalRunner(task_base_dir=task_dir)
    runner.run(config)
