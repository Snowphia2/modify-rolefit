"""启动 Ingolstadt7 MAPPO，结果自动写入 outputs-2609 当天目录。"""

import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.sumo_ingolstadt import IngolstadtEnv
from mmarl_custom.customized_envs.sumo_ingolstadt.exp_config import IngolstadtConfig

ConfigStore.instance().store(name='config', node=IngolstadtConfig)


@hydra.main(version_base=None, config_name='config')
def main(cfg: IngolstadtConfig) -> None:
    IngolstadtEnv.run(cfg)


if __name__ == '__main__':
    main()
