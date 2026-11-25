"""
MAPPO 基线训练配置（平地 + 原版 Reward）。

设计目标：
- 不新增 customized_env 模块，只在 runs 下新增一个入口文件
- 复用 mw_original_reward 的环境与 override
- 显式注入 flat terrain，避免 raw 的随机起伏地形
- 保持 max_cycles=500，先把基础步态学出来
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import ModelConfig, TrainConfig, WandbConfig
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
class MAPPOTrainAlgoConfig(MWOriginalRewardTrainAlgoConfig):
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
class RunConfig(MWOriginalRewardConfig):
    """MAPPO 平地基线运行配置。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    env_cfg: FlatTrainEnvConfig = field(default_factory=FlatTrainEnvConfig)
    eval_env_cfg: FlatEvalEnvConfig = field(default_factory=FlatEvalEnvConfig)
    train_algo_cfg: MAPPOTrainAlgoConfig = field(default_factory=MAPPOTrainAlgoConfig)
    mode: RunMode = RunMode.TRAIN
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-original-reward",
            group="multiwalker-flat",
            tags=["original-reward", "flat", "mappo"],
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
