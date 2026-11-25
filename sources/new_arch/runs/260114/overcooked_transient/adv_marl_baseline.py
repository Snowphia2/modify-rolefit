"""
ADV_MARL Baseline 训练配置

Overcooked Transient 环境的 ADV_MARL 算法 baseline 配置。
使用 MAPPO 算法底层，但采用 ADV_MARL 的特殊超参数。
支持课程学习。
"""

from dataclasses import dataclass, field
from typing import ClassVar
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.overcooked_transient import OvercookedTransientEnv
from mmarl_custom.customized_envs.overcooked_transient.exp_config import (
    OvercookedTransientConfig,
    OvercookedTransientTrainAlgoConfig,
    OvercookedTransientEnvConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import TrainConfig


@dataclass
class AdvMarlTrainAlgoConfig(OvercookedTransientTrainAlgoConfig):
    """ADV_MARL 训练算法配置（使用 MAPPO 底层，特殊超参数）"""

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            share_param=False,  # 关键差异：不共享参数
            clip_param=0.05,  # 关键差异：比常规 0.2 小
            ppo_epoch=5,
            fixed_order=True,
            actor_num_mini_batch=4,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=2_000_000,  # 2M 步课程学习
        )
    )


@dataclass
class RunConfig(OvercookedTransientConfig):
    """ADV_MARL Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.MAPPO  # ADV_MARL 使用 MAPPO 算法
    env_cfg: OvercookedTransientEnvConfig = field(
        default_factory=OvercookedTransientEnvConfig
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
    OvercookedTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
