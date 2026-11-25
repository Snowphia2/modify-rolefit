"""
MAPDN Multi-Scale - case141 Baseline 配置
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.configs.configs import WandbConfig
from mmarl_custom.customized_envs.mapdn_multi_scale import MapdnMultiScaleEnv
from mmarl_custom.customized_envs.mapdn_multi_scale.exp_config import (
    MapdnMultiScaleBaselineConfig,
    MapdnMultiScaleEnvConfig,
    MapdnSceneScale,
    MapdnMultiScaleEvalEnvConfig,
)


@dataclass
class RunConfig(MapdnMultiScaleBaselineConfig):
    """本次运行配置：case141 Baseline"""

    mode: RunMode = RunMode.TRAIN

    env_cfg: MapdnMultiScaleEnvConfig = field(
        default_factory=lambda: MapdnMultiScaleEnvConfig(
            scale=MapdnSceneScale.MEDIUM_141,
            transient_reward_enabled=False,  # 关闭暂态奖励
            extended_obs_enabled=False,  # 关闭扩展观测
        )
    )
    eval_env_cfg: MapdnMultiScaleEvalEnvConfig = field(
        default_factory=lambda: MapdnMultiScaleEvalEnvConfig(
            scale=MapdnSceneScale.MEDIUM_141,
            transient_reward_enabled=False,  # 关闭暂态奖励
            extended_obs_enabled=False,  # 关闭扩展观测
        )
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-mapdn-multi-scale",
            group="baseline",
            tags=["baseline", "case141", "mapdn", "multi-scale"],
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
