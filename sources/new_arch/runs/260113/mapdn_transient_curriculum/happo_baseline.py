"""
HAPPO Baseline 训练配置

MAPDN Transient Curriculum 环境的 HAPPO 算法 baseline 配置。
使用 best config 参数，禁用暂态奖励和扩展观测。
"""

from dataclasses import dataclass, field
from typing import ClassVar
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.mapdn_transient_curriculum import (
    MapdnTransientCurriculumEnv,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.exp_config import (
    MapdnTransientCurriculumConfig,
    MapdnTransientCurriculumTrainAlgoConfig,
    MapdnTransientCurriculumEnvConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import TrainConfig, ModelConfig


@dataclass
class HAPPOTrainAlgoConfig(MapdnTransientCurriculumTrainAlgoConfig):
    """HAPPO 训练算法配置（使用 best config 参数）"""

    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.00015,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
        )
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            share_param=False,  # HAPPO 关键差异：不共享参数
            fixed_order=False,  # HAPPO 关键差异：不固定顺序
            ppo_epoch=15,
            actor_num_mini_batch=2,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=3_200_000,  # 课程学习到 3.2M 步
        )
    )


@dataclass
class RunConfig(MapdnTransientCurriculumConfig):
    """HAPPO Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.HAPPO
    env_cfg: MapdnTransientCurriculumEnvConfig = field(
        default_factory=lambda: MapdnTransientCurriculumEnvConfig(
            transient_reward_enabled=False,  # Baseline 禁用暂态奖励
            extended_obs_enabled=False,  # Baseline 禁用扩展观测
        )
    )
    train_algo_cfg: HAPPOTrainAlgoConfig = field(default_factory=HAPPOTrainAlgoConfig)
    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MapdnTransientCurriculumEnv.run(cfg)


if __name__ == "__main__":
    main()
