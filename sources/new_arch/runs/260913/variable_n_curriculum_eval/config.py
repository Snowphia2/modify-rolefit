"""n=9 MultiWalker 基线 checkpoint 评估入口（仅评估，不训练）。

默认使用本仓库中的 ``mw_variable_n_curriculum_0116_n9`` 模型；如需替换，
可在命令行覆盖 ``checkpoint.path``。
"""

from dataclasses import dataclass, field
import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.configs import CheckpointConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_grid_playbook import ContinuousGridEntry
from mmarl_custom.customized_envs.multiwalker_transient_continuous_variable_n import (
    MultiWalkerTransientContinuousVariableNEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous_variable_n.exp_config import (
    VariableNEvalEnvConfig,
    VariableNEnvConfig,
    VariableNRunConfig,
)


BASELINE_CHECKPOINT = "mmarl_models/mw_variable_n_curriculum_0116_n9/models"


@dataclass
class RunConfig(VariableNRunConfig):
    """固定 n=9、原始观测/奖励的评估配置。"""

    mode: RunMode = RunMode.EVAL
    env_cfg: VariableNEnvConfig = field(
        default_factory=lambda: VariableNEnvConfig(
            n_walkers=9,
        )
    )
    eval_env_cfg: VariableNEvalEnvConfig = field(
        default_factory=lambda: VariableNEvalEnvConfig(
            n_walkers=9,
        )
    )
    def __post_init__(self) -> None:
        selected = [
            ContinuousGridEntry(weight_ratio=value, outage_walker_idx=None, outage_reduction=None)
            for value in (0.2, 0.8, 1.0, 1.5, 1.8)
        ] + [
            ContinuousGridEntry(weight_ratio=None, outage_walker_idx=idx, outage_reduction=0.8)
            for idx in (4, 8)
        ]
        if self.eval_env_cfg.eval_playbook_specs:
            params = self.eval_env_cfg.eval_playbook_specs[0].params
            if hasattr(params, "explicit_entries"):
                params.explicit_entries = selected

    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=BASELINE_CHECKPOINT)
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """启动评估。"""
    MultiWalkerTransientContinuousVariableNEnv.run(cfg)


if __name__ == "__main__":
    main()
