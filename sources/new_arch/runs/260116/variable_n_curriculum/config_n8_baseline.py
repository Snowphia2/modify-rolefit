"""
MultiWalker 可变 Agent 数量课程学习 Baseline 运行配置（n_walkers=8）

Baseline 约束：
- 原始 obs（baseline_compatible_obs=True）
- 原始 reward（reward_mode="pettingzoo_original"）
"""

from dataclasses import dataclass, field
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.multiwalker_transient_continuous_variable_n import (
    MultiWalkerTransientContinuousVariableNEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous_variable_n.exp_config import (
    VariableNRunConfig,
    VariableNEnvConfig,
    VariableNEvalEnvConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(VariableNRunConfig):
    """本次运行配置（n_walkers=8，baseline）"""

    mode: RunMode = RunMode.TRAIN

    env_cfg: VariableNEnvConfig = field(
        default_factory=lambda: VariableNEnvConfig(
            n_walkers=8,
            reward_mode="pettingzoo_original",
            baseline_compatible_obs=True,
        )
    )
    eval_env_cfg: VariableNEvalEnvConfig = field(
        default_factory=lambda: VariableNEvalEnvConfig(
            n_walkers=8,
            reward_mode="pettingzoo_original",
            baseline_compatible_obs=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerTransientContinuousVariableNEnv.run(cfg)


if __name__ == "__main__":
    main()
