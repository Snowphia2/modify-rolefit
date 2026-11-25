"""
W/O Disturb Obs 消融实验评估任务

专门用于评估 MW_ABLATION_PHASE_REWARD_WO_DISTURB_OBS_0114。
该 checkpoint 使用独立的 customized_env（multiwalker_wo_disturb_obs），
需要单独的 module_path。
"""

from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner, EvalMode
from sources.new_arch.eval_runs.checkpoints import (
    MW_ABLATION_PHASE_REWARD_WO_DISTURB_OBS_0114,
)


@dataclass
class WoDisturbObsEvalConfig(EvalTaskConfig):
    eval_mode: EvalMode = EvalMode.EVAL_EVERY
    task_name: str = "wo_disturb_obs_eval"
    # 使用 wo_disturb_obs 专用的 module
    module_path: str = "sources.new_arch.runs.260105.transient_continuous_ablation.config_wo_disturb"
    checkpoints: list = field(
        default_factory=lambda: [
            MW_ABLATION_PHASE_REWARD_WO_DISTURB_OBS_0114,
        ]
    )
    extra_overrides: list[str] = field(
        default_factory=lambda: [
            "eval_algo_cfg.eval.eval_episodes=5",
            "eval_algo_cfg.eval.n_eval_rollout_threads=13",
        ]
    )
    parallel: bool = True
    n_threads: int = 13


if __name__ == "__main__":
    from pathlib import Path

    config = WoDisturbObsEvalConfig()
    task_dir = Path(__file__).parent
    runner = EvalRunner(task_base_dir=task_dir)
    runner.run(config)
