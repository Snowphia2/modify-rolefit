"""
MultiWalker W/O Disturb Obs 环境运行配置

消融实验 4：阶段化 reward + 精简扩展 obs (w/o disturb)
- 保留：零一二阶观测（vel/acc/phase）、phase-reward、课程学习
- 去掉：weight obs、outage one-hot obs
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.multiwalker_wo_disturb_obs import (
    MultiWalkerWoDisturbObsEnv,
)
from mmarl_custom.customized_envs.multiwalker_wo_disturb_obs.exp_config import (
    WoDisturbObsRunConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(WoDisturbObsRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerWoDisturbObsEnv.run(cfg)


if __name__ == "__main__":
    main()
