"""
MAPDN Transient 训练配置

使用暂态/稳态自适应框架的 MAPDN 电压控制实验。
"""

from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.mapdn_transient import (
    MapdnTransientEnv,
    MapdnTransientConfig,
)


@dataclass
class RunConfig(MapdnTransientConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    MapdnTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
