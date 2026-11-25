"""
MAPPO 恢复训练配置（从 n=3 baseline_normal 接到平地原版 reward）。

目标：
- 直接复用当前机器上可用的 n=3 MAPPO checkpoint
- 迁移到真正 flat 地形
- 保持原版 reward / 原始 31 维观测
- 将 episode_length 降到 500，专门针对“先学稳走”目标微调
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import (
    CheckpointConfig,
    ModelConfig,
    TrainConfig,
    WandbConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.mw_original_reward import MWOriginalRewardEnv
from mmarl_custom.customized_envs.mw_original_reward.exp_config import (
    MWOriginalRewardConfig,
    MWOriginalRewardEnvConfig,
    MWOriginalRewardEvalEnvConfig,
    MWOriginalRewardTrainAlgoConfig,
)


class FlatTrainEnvConfig(MWOriginalRewardEnvConfig):
    """训练环境：原版 reward + 真正平地。"""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.scenario = "raw"
        self.terrain_length = 600
        self.max_cycles = 500
        self.n_walkers = 3
        self.terminate_reward = -10.0

    def to_harl_env_args(self) -> dict[str, Any]:
        env_args = super().to_harl_env_args()
        env_args["terrain_config"] = [{"type": "flat", "length": self.terrain_length}]
        return env_args


class FlatEvalEnvConfig(MWOriginalRewardEvalEnvConfig):
    """评估环境：与训练一致。"""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.scenario = "raw"
        self.terrain_length = 600
        self.max_cycles = 500
        self.n_walkers = 3
        self.terminate_reward = -10.0

    def to_harl_env_args(self) -> dict[str, Any]:
        env_args = super().to_harl_env_args()
        env_args["terrain_config"] = [{"type": "flat", "length": self.terrain_length}]
        return env_args


@dataclass
class ContinueTrainAlgoConfig(MWOriginalRewardTrainAlgoConfig):
    """续训算法配置：基本贴近 baseline_normal 原始超参。"""

    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.0001,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
        )
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            ppo_epoch=5,
            critic_epoch=5,
            actor_num_mini_batch=4,
            share_param=True,
            fixed_order=True,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=20_000_000,
            n_rollout_threads=20,
            episode_length=500,
        )
    )


@dataclass
class RunConfig(MWOriginalRewardConfig):
    """从 baseline_normal 恢复到平地原版 reward 的运行配置。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    env_cfg: FlatTrainEnvConfig = field(default_factory=FlatTrainEnvConfig)
    eval_env_cfg: FlatEvalEnvConfig = field(default_factory=FlatEvalEnvConfig)
    train_algo_cfg: ContinueTrainAlgoConfig = field(
        default_factory=ContinueTrainAlgoConfig
    )
    mode: RunMode = RunMode.TRAIN
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            path="/root/2512-mmarl/mmarl_models/baseline_normal/models",
        )
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-original-reward",
            group="multiwalker-flat-continue",
            tags=["original-reward", "flat", "resume", "baseline-normal"],
            sync_tensorboard=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数。"""
    MWOriginalRewardEnv.run(cfg)


if __name__ == "__main__":
    main()
