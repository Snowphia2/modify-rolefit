"""
MAPDN Multi-Scale - case141 主实验配置
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.configs.configs import WandbConfig
from mmarl_custom.customized_envs.mapdn_multi_scale import MapdnMultiScaleEnv
from mmarl_custom.customized_envs.mapdn_multi_scale.exp_config import (
    MapdnMultiScaleConfig,
    MapdnMultiScaleEnvConfig,
    MapdnSceneScale,
    MapdnMultiScaleEvalEnvConfig,
)


@dataclass
class RunConfig(MapdnMultiScaleConfig):
    """本次运行配置：case141 场景"""

    mode: RunMode = RunMode.TRAIN

    env_cfg: MapdnMultiScaleEnvConfig = field(
        default_factory=lambda: MapdnMultiScaleEnvConfig(
            scale=MapdnSceneScale.MEDIUM_141,
        )
    )
    eval_env_cfg: MapdnMultiScaleEvalEnvConfig = field(
        default_factory=lambda: MapdnMultiScaleEvalEnvConfig(
            scale=MapdnSceneScale.MEDIUM_141,
        )
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-mapdn-multi-scale",
            group="main",
            tags=["main", "case141", "mapdn", "multi-scale"],
            sync_tensorboard=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    MapdnMultiScaleEnv.run(cfg)


if __name__ == "__main__":
    main()
