"""SUMO 3x3 自然车流 HAPPO baseline 训练入口。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import ModelConfig, TrainConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.sumo_multi_scale import (
    SumoMultiScaleConfig,
    SumoMultiScaleEnv,
)
from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import (
    SumoMultiScaleEnvConfig,
    SumoMultiScaleTrainAlgoConfig,
    SumoSceneScale,
)


@dataclass
class Natural3x3EnvConfig(SumoMultiScaleEnvConfig):
    """3x3 原始路线：不注入 surge、lane-close 或路口动作扰动。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = []
        self.eval_playbook_specs = []


@dataclass
class HAPPOTrainAlgoConfig(SumoMultiScaleTrainAlgoConfig):
    """适用于 9 个独立路口策略的 HAPPO 配置。"""

    algo_id: AlgoId = AlgoId.HAPPO
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.0001,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
        )
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            share_param=False,
            fixed_order=False,
            ppo_epoch=15,
            actor_num_mini_batch=2,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(num_env_steps=2_000_000)
    )


@dataclass
class RunConfig(SumoMultiScaleConfig):
    """HAPPO 的 3x3 自然车流训练配置。"""

    _algo_id: ClassVar = AlgoId.HAPPO
    mode: RunMode = RunMode.TRAIN
    env_cfg: Natural3x3EnvConfig = field(
        default_factory=lambda: Natural3x3EnvConfig(
            scale=SumoSceneScale.MEDIUM_3x3,
            extended_obs_enabled=False,
            transient_reward_enabled=False,
        )
    )
    eval_env_cfg: Natural3x3EnvConfig = field(
        default_factory=lambda: Natural3x3EnvConfig(
            scale=SumoSceneScale.MEDIUM_3x3,
            extended_obs_enabled=False,
            transient_reward_enabled=False,
        )
    )
    train_algo_cfg: HAPPOTrainAlgoConfig = field(default_factory=HAPPOTrainAlgoConfig)
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-3x3-baseline",
            group="natural_3x3_happo",
            tags=["sumo", "3x3", "natural", "baseline", "happo"],
            sync_tensorboard=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    SumoMultiScaleEnv.run(cfg)


if __name__ == "__main__":
    main()
