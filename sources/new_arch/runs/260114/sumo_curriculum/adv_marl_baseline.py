"""
ADV_MARL Baseline 训练配置

SUMO Curriculum 环境的 ADV_MARL 算法 baseline 配置。
使用 MAPPO 算法底层，但采用 ADV_MARL 的特殊超参数。
禁用暂态奖励和扩展观测。
"""

from dataclasses import dataclass, field
from typing import ClassVar
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.sumo_curriculum import SumoCurriculumEnv
from mmarl_custom.customized_envs.sumo_curriculum.exp_config import (
    SumoCurriculumConfig,
    SumoCurriculumTrainAlgoConfig,
    SumoCurriculumEnvConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import TrainConfig


@dataclass
class AdvMarlTrainAlgoConfig(SumoCurriculumTrainAlgoConfig):
    """ADV_MARL 训练算法配置（使用 MAPPO 底层，特殊超参数）"""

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
            num_env_steps=2_000_000,
        )
    )


@dataclass
class RunConfig(SumoCurriculumConfig):
    """ADV_MARL Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.MAPPO  # ADV_MARL 使用 MAPPO 算法
    env_cfg: SumoCurriculumEnvConfig = field(
        default_factory=lambda: SumoCurriculumEnvConfig(
            transient_reward_enabled=False,  # Baseline 禁用暂态奖励
            extended_obs_enabled=False,  # Baseline 禁用扩展观测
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
    SumoCurriculumEnv.run(cfg)


if __name__ == "__main__":
    main()
