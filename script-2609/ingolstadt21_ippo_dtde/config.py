"""启动Ingolstadt21独立PPO，本地观测/奖励、独立actor/critic。"""

import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.sumo_ingolstadt21 import Ingolstadt21DTDEEnv
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21DTDEConfig

ConfigStore.instance().store(name='config', node=Ingolstadt21DTDEConfig)


@hydra.main(version_base=None, config_name='config')
def main(cfg: Ingolstadt21DTDEConfig) -> None:
    Ingolstadt21DTDEEnv.run(cfg)


if __name__ == '__main__':
    main()
