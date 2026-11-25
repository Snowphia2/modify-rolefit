"""
MAPPO 在 raw 场景下继续训练平地原版 reward 模型。

设计意图：
- 单独保留一个新的 run 入口，避免和之前 260701 的试验混在一起
- 继续使用 scenario='raw'，但显式注入 flat terrain，确保训练地形就是平地
- 从当前可用的 baseline_normal checkpoint 继续训练，降低起步成本
- 保持 max_cycles=500，先把基础稳定步态巩固住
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


class RawFlatTrainEnvConfig(MWOriginalRewardEnvConfig):
    """训练环境：raw 场景下显式指定 flat terrain。"""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.scenario = "raw"
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3
        self.terminate_reward = -10.0

    def to_harl_env_args(self) -> dict[str, Any]:
        env_args = super().to_harl_env_args()
        env_args["terrain_config"] = [{"type": "flat", "length": self.terrain_length}]
        return env_args


class RawFlatEvalEnvConfig(MWOriginalRewardEvalEnvConfig):
    """评估环境：与训练环境一致。"""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.scenario = "raw"
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3
        self.terminate_reward = -10.0

    def to_harl_env_args(self) -> dict[str, Any]:
        env_args = super().to_harl_env_args()
        env_args["terrain_config"] = [{"type": "flat", "length": self.terrain_length}]
        return env_args


@dataclass
class ContinueTrainAlgoConfig(MWOriginalRewardTrainAlgoConfig):
    """续训算法配置：贴近 baseline_normal。"""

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
            episode_length=1000,
        )
    )


@dataclass
class RunConfig(MWOriginalRewardConfig):
    """raw 平地 original reward 续训配置。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    env_cfg: RawFlatTrainEnvConfig = field(default_factory=RawFlatTrainEnvConfig)
    eval_env_cfg: RawFlatEvalEnvConfig = field(default_factory=RawFlatEvalEnvConfig)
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
            group="multiwalker-raw-flat-continue",
            tags=["raw", "flat", "original-reward", "resume", "baseline-normal"],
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
