"""
MultiWalker 可变 Agent 数量课程学习运行配置（n_walkers=7）

课程学习策略：
- 阶段 1 (0-20M)：无扰动
- 阶段 2 (20M-30M)：连续 Weight 扰动 [0.2, 2.0]
- 阶段 3 (30M-40M)：Outage 扰动（固定 80%，每个 walker 约 1.43M 步）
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
    """本次运行配置（n_walkers=7）"""

    mode: RunMode = RunMode.TRAIN
    
    env_cfg: VariableNEnvConfig = field(
        default_factory=lambda: VariableNEnvConfig(n_walkers=7)
    )
    eval_env_cfg: VariableNEvalEnvConfig = field(
        default_factory=lambda: VariableNEvalEnvConfig(n_walkers=7)
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerTransientContinuousVariableNEnv.run(cfg)


if __name__ == "__main__":
    main()
