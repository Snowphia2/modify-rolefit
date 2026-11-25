"""启动Ingolstadt21 MAPPO集中训练、本地执行。"""

import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.sumo_ingolstadt21 import Ingolstadt21Env
from mmarl_custom.customized_envs.sumo_ingolstadt21.exp_config import Ingolstadt21Config

ConfigStore.instance().store(name='config', node=Ingolstadt21Config)


@hydra.main(version_base=None, config_name='config')
def main(cfg: Ingolstadt21Config) -> None:
    Ingolstadt21Env.run(cfg)


if __name__ == '__main__':
    main()
