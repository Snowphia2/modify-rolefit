"""
MultiWalker No Outage Phase 评估任务

评估无 Outage 连续暂态环境训练的模型在 30 组 Weight 参数下的表现。
使用分 rank 的 Weight 网格测试 Playbook（eval_playbook_specs）：
- 30 组 Weight 参数（0.1~3.0 等步长分布）
- 双窗口扰动（200-700, 1200-1700）
- 无 Outage 组（outage_walker_indices=[]）

对比 checkpoint：
- MW_NO_OUTAGE_PHASE_0121: 无 Outage Phase Reward 训练模型
- MW_OLD_SWEEP_BEST: 旧 MAPPO sweep best baseline
- MW_OLD_HAPPO_BEST: 旧 HAPPO best baseline
- MW_OLD_HASAC_BEST: 旧 HASAC best baseline
"""

from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner
from sources.new_arch.eval_runs.checkpoints import (
    MW_NO_OUTAGE_PHASE_0121,
    MW_OLD_SWEEP_BEST,
    MW_OLD_HAPPO_BEST,
    MW_OLD_HASAC_BEST,
    CURRICULUM_BASELINE_HAPPO,
    CURRICULUM_BASELINE_MAPPO,
)


@dataclass
class NoOutagePhaseEvalConfig(EvalTaskConfig):
    """MultiWalker No Outage Phase 评估配置"""

    task_name: str = "no_outage_phase_eval"

    # 使用 no_outage 环境配置作为基础
    # 这样我们可以使用 eval_playbook_specs 中的分 rank 网格测试
    # eval_playbook_specs 会自动应用到评估环境
    module_path: str = (
        "sources.new_arch.runs.260120.multiwalker_transient_continuous_no_outage.config"
    )

    checkpoints: list = field(
        default_factory=lambda: [
            MW_NO_OUTAGE_PHASE_0121,
            MW_OLD_SWEEP_BEST,
            MW_OLD_HAPPO_BEST,
            MW_OLD_HASAC_BEST,
            CURRICULUM_BASELINE_HAPPO,
            CURRICULUM_BASELINE_MAPPO,
        ]
    )

    # 额外的覆盖配置
    extra_overrides: list[str] = field(
        default_factory=lambda: [
            # 设置评估参数
            # eval_episodes 应该足够覆盖所有 rank 组合（30 组 Weight）
            # 每个 rank 会分配到不同的参数组合，所以需要足够的 episodes 来测试所有组合
            "eval_algo_cfg.eval.eval_episodes=2",  # 评估 1 个 episode（30 个并行线程会覆盖所有参数组合）
            "eval_algo_cfg.eval.n_eval_rollout_threads=30",  # 30 个并行线程（对应 30 组 Weight 参数）
            # baseline checkpoint 需要兼容原始观测维度
            # 注意：MW_NO_OUTAGE_PHASE_0121 不需要 baseline_compatible_obs，因为它使用扩展观测
            # 但 baseline checkpoint 需要，所以我们需要为每个 baseline 单独设置 override
            # 这里通过 checkpoint 的 default_overrides 已经设置了，无需额外覆盖
        ]
    )

    parallel: bool = True
    n_threads: int = 30  # 30 个线程（对应 30 组 Weight 评估参数）


if __name__ == "__main__":
    from pathlib import Path

    config = NoOutagePhaseEvalConfig()
    # 使用任务目录路径（脚本所在目录）
    task_dir = Path(__file__).parent
    runner = EvalRunner(task_base_dir=task_dir)
    runner.run(config)
