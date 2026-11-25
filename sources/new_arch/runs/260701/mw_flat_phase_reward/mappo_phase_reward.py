"""
MAPPO 训练配置（平地 + phase_reward）。

设计目标：
- 只在 runs 下新增入口文件
- 复用 multiwalker_transient_continuous 的现有能力
- 显式使用 flat 地形
- 使用 phase_reward，但关闭课程学习与评估网格，便于和原版 reward 做干净对照
"""

from dataclasses import dataclass, field
from typing import Any

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import ModelConfig, TrainConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
from mmarl_custom.customized_envs.multiwalker_transient_continuous import (
    MultiWalkerTransientContinuousEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    ContinuousEnvConfig,
    ContinuousEvalEnvConfig,
    ContinuousRunConfig,
    ContinuousTrainAlgoConfig,
)


@dataclass
class FlatPhaseRewardEnvConfig(ContinuousEnvConfig):
    """训练环境：平地 + phase_reward，无课程学习。"""

    reward_mode: str = "phase_reward"
    baseline_compatible_obs: bool = False

    def __post_init__(self) -> None:
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 500
        self.n_walkers = 3

        self.playbook_specs = []
        self.metric_cfgs = [
            *self.get_default_metric_specs(),
            MetricSpec(
                name="transient_phase",
                impl_id="multiwalker.transient_phase",
                params=None,
            ),
        ]

    def to_harl_env_args(self) -> dict[str, Any]:
        env_args = super().to_harl_env_args()
        env_args["terrain_config"] = [{"type": "flat", "length": self.terrain_length}]
        return env_args


@dataclass
class FlatPhaseRewardEvalEnvConfig(ContinuousEvalEnvConfig):
    """评估环境：平地 + phase_reward，无评估网格。"""

    reward_mode: str = "phase_reward"
    baseline_compatible_obs: bool = False

    def __post_init__(self) -> None:
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 500
        self.n_walkers = 3

        self.eval_playbook_specs = []
        self.metric_cfgs = [
            *self.get_default_metric_specs(),
            MetricSpec(
                name="transient_phase",
                impl_id="multiwalker.transient_phase",
                params=None,
            ),
        ]

    def to_harl_env_args(self) -> dict[str, Any]:
        env_args = super().to_harl_env_args()
        env_args["terrain_config"] = [{"type": "flat", "length": self.terrain_length}]
        return env_args


@dataclass
class MAPPOTrainAlgoConfig(ContinuousTrainAlgoConfig):
    """MAPPO 训练算法配置。"""

    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.001,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
        )
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            ppo_epoch=10,
            critic_epoch=5,
            actor_num_mini_batch=1,
            share_param=True,
            fixed_order=True,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=40_000_000,
            episode_length=500,
        )
    )


@dataclass
class RunConfig(ContinuousRunConfig):
    """平地 + phase_reward 运行配置。"""

    env_cfg: FlatPhaseRewardEnvConfig = field(default_factory=FlatPhaseRewardEnvConfig)
    eval_env_cfg: FlatPhaseRewardEvalEnvConfig = field(
        default_factory=FlatPhaseRewardEvalEnvConfig
    )
    train_algo_cfg: MAPPOTrainAlgoConfig = field(default_factory=MAPPOTrainAlgoConfig)
    mode: RunMode = RunMode.TRAIN
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-transient-continuous",
            group="multiwalker-flat",
            tags=["phase-reward", "flat", "mappo"],
            sync_tensorboard=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数。"""
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
