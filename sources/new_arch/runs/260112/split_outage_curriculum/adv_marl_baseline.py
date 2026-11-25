"""
ADV_MARL Baseline 训练配置（分阶段 Weight + Outage 课程学习）

超参数来源：sources/new_arch/runs/260111/adv_marl/config.py
继承 SplitOutageRunConfig 保留分阶段 Weight + Outage 课程学习 playbook，只覆写算法超参数。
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
class AdvMarlTrainAlgoConfig(ContinuousTrainAlgoConfig):
    """ADV_MARL 训练算法配置（来自 adv_marl 超参数）"""

    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.0005,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
        )
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            share_param=False,  # 关键差异：不共享参数
            clip_param=0.05,  # 关键差异：比常规 0.2 小
            ppo_epoch=5,
            fixed_order=True,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=30_000_000,  # 30M 步（Outage 阶段在 30M-40M）
        )
    )


@dataclass
class RunConfig(SplitOutageRunConfig):
    """ADV_MARL Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.MAPPO  # ADV_MARL 使用 MAPPO 算法
    env_cfg: SplitOutageEnvConfig = field(
        default_factory=lambda: SplitOutageEnvConfig(
            reward_mode="pettingzoo_original",
            baseline_compatible_obs=True,
        )
    )
    train_algo_cfg: AdvMarlTrainAlgoConfig = field(
        default_factory=AdvMarlTrainAlgoConfig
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
