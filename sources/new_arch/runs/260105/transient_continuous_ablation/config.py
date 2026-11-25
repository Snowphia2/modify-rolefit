"""
MultiWalker 连续暂态环境运行配置

消融实验：测试三种奖励模式和观测维度组合
- pettingzoo_original + baseline_compatible_obs=True
- pettingzoo_original + baseline_compatible_obs=False
- phase_reward + baseline_compatible_obs=False
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.multiwalker_transient_continuous import (
    MultiWalkerTransientContinuousEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    ContinuousRunConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(ContinuousRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()

