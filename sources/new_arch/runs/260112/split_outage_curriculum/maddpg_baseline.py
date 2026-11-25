"""
MADDPG Baseline 训练配置（分阶段 Weight + Outage 课程学习）

作为对照组，使用 MADDPG 算法在相同课程学习环境中进行训练。
禁用暂态奖励和扩展观测，使用原始 PettingZoo 奖励。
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
    SplitOutageEnvConfig,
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
    """MADDPG 训练算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    model: SACModelConfig = field(
        default_factory=lambda: SACModelConfig(
            lr=0.0005,
            critic_lr=0.001,
            hidden_sizes=[256, 256],
            final_activation_func="tanh",
        )
    )
    algo: DDPGParamConfig = field(
        default_factory=lambda: DDPGParamConfig(
            buffer_size=1000000,
            batch_size=2000,
            polyak=0.005,
            expl_noise=0.1,  # MADDPG 探索噪声
            n_step=5,
            share_param=False,
            fixed_order=True,  # MADDPG 默认固定顺序
        )
    )
    train: DDPGTrainConfig = field(
        default_factory=lambda: DDPGTrainConfig(
            num_env_steps=40_000_000,  # 40M 步（比 SplitWeight 多 10M）
            warmup_steps=10000,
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
class RunConfig(SplitOutageRunConfig):
    """MADDPG Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.MADDPG
    env_cfg: SplitOutageEnvConfig = field(
        default_factory=lambda: SplitOutageEnvConfig(
            reward_mode="pettingzoo_original",
            baseline_compatible_obs=True,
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
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
