"""
MAPPO Baseline 训练配置（分阶段 Weight + Outage 课程学习）

超参数来源：results/models/handpicked/mw/pettingzoo_mw/multiwalker/mappo/best/config.json
"""

from dataclasses import dataclass, field
from typing import ClassVar
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.multiwalker_transient_continuous import (
    MultiWalkerTransientContinuousEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    SplitOutageRunConfig,
    ContinuousTrainAlgoConfig,
    SplitOutageEnvConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import ModelConfig, TrainConfig


@dataclass
class MAPPOTrainAlgoConfig(ContinuousTrainAlgoConfig):
    """MAPPO 训练算法配置（来自 handpicked 超参数）"""

    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.001,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
        )
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            ppo_epoch=10,
            critic_epoch=5,
            actor_num_mini_batch=1,
            share_param=True,
            fixed_order=True,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=40_000_000,  # 40M 步（比 SplitWeight 多 10M）
            episode_length=500,
        )
    )


@dataclass
class RunConfig(SplitOutageRunConfig):
    """MAPPO Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.MAPPO
    env_cfg: SplitOutageEnvConfig = field(
        default_factory=lambda: SplitOutageEnvConfig(
            reward_mode="pettingzoo_original",
            baseline_compatible_obs=True,
        )
    )
    train_algo_cfg: MAPPOTrainAlgoConfig = field(
        default_factory=MAPPOTrainAlgoConfig
    )
    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
