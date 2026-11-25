"""
MultiWalker 暂态奖励环境运行配置

使用阶段化动态奖励训练。
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.multiwalker_transient_reward import (
    MultiWalkerTransientRewardEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_reward.exp_config import (
    TransientRewardRunConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(TransientRewardRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerTransientRewardEnv.run(cfg)


if __name__ == "__main__":
    main()
