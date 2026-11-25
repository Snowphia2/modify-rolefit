"""
MultiWalker 分阶段 Weight + Outage 课程学习运行配置（Phase Reward + Extended Obs）

基于 sources/new_arch/results/260104/1839/10-536-pettingzoo_mw/train/result/config.json 的超参数

环境配置：
- reward_mode=phase_reward（阶段化动态奖励）
- baseline_compatible_obs=False（扩展观测维度）

课程学习策略：
- 阶段 1 (0-20M)：无扰动
- 阶段 2 (20M-25M)：Small Weight (0.2~1.0)
- 阶段 3 (25M-30M)：Large Weight (1.0~2.0)
- 阶段 4 (30M-33M)：Outage Walker 0
- 阶段 5 (33M-36M)：Outage Walker 1
- 阶段 6 (36M-39M)：Outage Walker 2
- 阶段 7 (39M-40M)：随机 Outage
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
class PhaseRewardTrainAlgoConfig(ContinuousTrainAlgoConfig):
    """训练算法配置（来自 260104 实验结果）"""

    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.001,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
        )
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            ppo_epoch=5,
            critic_epoch=5,
            actor_num_mini_batch=2,
            share_param=True,
            fixed_order=True,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=40_000_000,
            episode_length=1000,
        )
    )


@dataclass
class RunConfig(SplitOutageRunConfig):
    """Phase Reward + Extended Obs 运行配置"""

    _algo_id: ClassVar = AlgoId.MAPPO
    env_cfg: SplitOutageEnvConfig = field(
        default_factory=lambda: SplitOutageEnvConfig(
            reward_mode="phase_reward",
            baseline_compatible_obs=False,
        )
    )
    train_algo_cfg: PhaseRewardTrainAlgoConfig = field(
        default_factory=PhaseRewardTrainAlgoConfig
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
