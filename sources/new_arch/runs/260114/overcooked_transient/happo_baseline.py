"""
HAPPO Baseline 训练配置

Overcooked Transient 环境的 HAPPO 算法 baseline 配置。
使用 best config 参数，支持课程学习。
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
class HAPPOTrainAlgoConfig(OvercookedTransientTrainAlgoConfig):
    """HAPPO 训练算法配置（使用 best config 参数）"""

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            share_param=False,  # HAPPO 关键差异：不共享参数
            fixed_order=False,  # HAPPO 关键差异：不固定顺序
            ppo_epoch=15,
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
    """HAPPO Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.HAPPO
    env_cfg: OvercookedTransientEnvConfig = field(
        default_factory=OvercookedTransientEnvConfig
    )
    train_algo_cfg: HAPPOTrainAlgoConfig = field(default_factory=HAPPOTrainAlgoConfig)
    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    OvercookedTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
