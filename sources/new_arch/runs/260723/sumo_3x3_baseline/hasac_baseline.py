"""SUMO 3x3 自然车流 HASAC baseline 训练入口。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import (
    BaseHASACAlgoConfig,
    SACModelConfig,
    SACParamConfig,
    SACTrainConfig,
)
from mmarl.framework.core.configs.configs import EvalConfig, SeedConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.sumo_multi_scale import (
    SumoMultiScaleConfig,
    SumoMultiScaleEnv,
)
from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import (
    SumoMultiScaleEnvConfig,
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
class HASACTrainAlgoConfig(BaseHASACAlgoConfig):
    """沿用 SUMO HASAC 基线的 off-policy 超参数。"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    model: SACModelConfig = field(
        default_factory=lambda: SACModelConfig(
            lr=0.001,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
            final_activation_func="tanh",
        )
    )
    algo: SACParamConfig = field(
        default_factory=lambda: SACParamConfig(
            alpha=0.2,
            auto_alpha=False,
            batch_size=256,
            buffer_size=20_000,
            n_step=3,
            polyak=0.005,
            share_param=False,
            fixed_order=False,
        )
    )
    train: SACTrainConfig = field(
        default_factory=lambda: SACTrainConfig(
            num_env_steps=2_000_000,
            warmup_steps=10_000,
            train_interval=50,
            update_per_train=1,
            eval_interval=2_500,
        )
    )
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=4,
            eval_episodes=8,
        )
    )


@dataclass
class RunConfig(SumoMultiScaleConfig):
    """HASAC 的 3x3 自然车流训练配置。"""

    _algo_id: ClassVar = AlgoId.HASAC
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
    train_algo_cfg: HASACTrainAlgoConfig = field(default_factory=HASACTrainAlgoConfig)
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-3x3-baseline",
            group="natural_3x3_hasac",
            tags=["sumo", "3x3", "natural", "baseline", "hasac"],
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
