"""
n checkpoints × m envs 交叉测试任务

对比不同 checkpoint 在不同环境（baseline_env 和 transient_continuous_env）下的表现。
"""

from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import CrossProductEvalConfig, CrossProductEvalRunner
from sources.new_arch.eval_runs.checkpoints import (
    BASELINE_RUN_FAST,
    BASELINE_NORMAL,
    PHASE2_20M,
    TRANSIENT_REWARD_BEST,
    TRANSIENT_CONTINUOUS_ABLATION,
    FIXED_HYPER_NORMAL_OBS_NORMAL_REWARD,
    FIXED_HYPER_EXT_OBS_NORMAL_REWARD,
    FIXED_HYPER_EXT_OBS_PHASE_REWARD,
)
from sources.new_arch.eval_runs.envs import (
    BASELINE_ENV,
    TRANSIENT_CONTINUOUS_ENV,
)


@dataclass
class CrossEnvComparisonConfig(CrossProductEvalConfig):
    """交叉环境对比评估任务配置"""

    task_name: str = "cross_env_comparison"
    envs: list = field(default_factory=lambda: [
        BASELINE_ENV,
        TRANSIENT_CONTINUOUS_ENV,
    ])
    checkpoints: list = field(default_factory=lambda: [
        BASELINE_RUN_FAST,
        BASELINE_NORMAL,
        PHASE2_20M,
        TRANSIENT_REWARD_BEST,
        TRANSIENT_CONTINUOUS_ABLATION,
        FIXED_HYPER_NORMAL_OBS_NORMAL_REWARD,
        FIXED_HYPER_EXT_OBS_NORMAL_REWARD,
        FIXED_HYPER_EXT_OBS_PHASE_REWARD,
    ])
    extra_overrides: list[str] = field(default_factory=lambda: [
        "eval_algo_cfg.eval.eval_episodes=100 eval_algo_cfg.eval.n_eval_rollout_threads=10"
    ])
    parallel: bool = True
    n_threads: int = 10


if __name__ == "__main__":
    from pathlib import Path

    config = CrossEnvComparisonConfig()
    # 使用任务目录路径（脚本所在目录）
    task_dir = Path(__file__).parent
    runner = CrossProductEvalRunner(task_base_dir=task_dir)
    runner.run(config)
