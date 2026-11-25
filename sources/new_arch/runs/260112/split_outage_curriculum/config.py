"""
MultiWalker 分阶段 Weight + Outage 课程学习运行配置

课程学习策略：
- 阶段 1 (0-20M)：无扰动
- 阶段 2 (20M-25M)：Small Weight (0.2~1.0)
- 阶段 3 (25M-30M)：Large Weight (1.0~2.0)
- 阶段 4 (30M-33M)：Outage Walker 0
- 阶段 5 (33M-36M)：Outage Walker 1
- 阶段 6 (36M-39M)：Outage Walker 2
- 阶段 7 (39M-40M)：随机 Outage
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.multiwalker_transient_continuous import (
    MultiWalkerTransientContinuousEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    SplitOutageRunConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(SplitOutageRunConfig):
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
