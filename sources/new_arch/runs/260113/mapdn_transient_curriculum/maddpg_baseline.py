"""
MADDPG Baseline 训练配置

MAPDN Transient Curriculum 环境的 MADDPG 算法 baseline 配置。
使用优化后的参数配置，禁用暂态奖励和扩展观测。
"""

from dataclasses import dataclass, field
from typing import ClassVar
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.mapdn_transient_curriculum import MapdnTransientCurriculumEnv
from mmarl_custom.customized_envs.mapdn_transient_curriculum.exp_config import (
    MapdnTransientCurriculumConfig,
    MapdnTransientCurriculumEnvConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import (
    BaseMADDPGAlgoConfig,
    DDPGParamConfig,
    SACModelConfig,
    DDPGTrainConfig,
)
from mmarl.framework.core.configs.configs import SeedConfig, DeviceConfig, EvalConfig


@dataclass
class MADDPGTrainAlgoConfig(BaseMADDPGAlgoConfig):
    """MADDPG 训练算法配置（使用优化后的参数）"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=True,
            cuda_deterministic=False,
        )
    )
    model: SACModelConfig = field(
        default_factory=lambda: SACModelConfig(
            lr=0.0005,
            critic_lr=0.001,
            hidden_sizes=[128, 128],
            final_activation_func="tanh",
        )
    )
    algo: DDPGParamConfig = field(
        default_factory=lambda: DDPGParamConfig(
            buffer_size=1250,  # 极小 buffer，快速采样
            batch_size=500,
            polyak=0.005,
            expl_noise=0.1,  # MADDPG 探索噪声
            n_step=1,
            share_param=False,
            fixed_order=True,  # MADDPG 默认固定顺序
        )
    )
    train: DDPGTrainConfig = field(
        default_factory=lambda: DDPGTrainConfig(
            num_env_steps=3_200_000,  # 课程学习到 3.2M 步
            warmup_steps=50000,
            train_interval=50,
            update_per_train=1,
        )
    )
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=20,
            eval_episodes=40,
        )
    )


@dataclass
class RunConfig(MapdnTransientCurriculumConfig):
    """MADDPG Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.MADDPG
    env_cfg: MapdnTransientCurriculumEnvConfig = field(
        default_factory=lambda: MapdnTransientCurriculumEnvConfig(
            transient_reward_enabled=False,  # Baseline 禁用暂态奖励
            extended_obs_enabled=False,  # Baseline 禁用扩展观测
        )
    )
    train_algo_cfg: MADDPGTrainAlgoConfig = field(
        default_factory=MADDPGTrainAlgoConfig
    )
    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MapdnTransientCurriculumEnv.run(cfg)


if __name__ == "__main__":
    main()
