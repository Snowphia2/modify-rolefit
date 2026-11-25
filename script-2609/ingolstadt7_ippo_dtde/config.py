"""手动启动 Ingolstadt7 独立 PPO（DTDE）。"""

import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.sumo_ingolstadt import IngolstadtDTDEEnv
from mmarl_custom.customized_envs.sumo_ingolstadt.dtde_config import IngolstadtDTDEConfig

ConfigStore.instance().store(name='config', node=IngolstadtDTDEConfig)


@hydra.main(version_base=None, config_name='config')
def main(cfg: IngolstadtDTDEConfig) -> None:
    IngolstadtDTDEEnv.run(cfg)


if __name__ == '__main__':
    main()
