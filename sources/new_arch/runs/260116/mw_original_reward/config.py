"""
MultiWalker 原版 Reward 运行配置

使用原版 PettingZoo MultiWalker 的 reward 设计。
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.mw_original_reward import MWOriginalRewardEnv
from mmarl_custom.customized_envs.mw_original_reward.exp_config import (
    MWOriginalRewardConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(MWOriginalRewardConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MWOriginalRewardEnv.run(cfg)


if __name__ == "__main__":
    main()
