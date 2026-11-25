"""
HASAC Baseline 训练配置（分阶段 Weight + Outage 课程学习）

超参数来源：results/models/handpicked/mw/pettingzoo_mw/multiwalker/hasac/best/seed-00001-2025-07-25-16-28-45-896/config.json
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
    BaseHASACAlgoConfig,
    SACParamConfig,
    SACModelConfig,
    SACTrainConfig,
)
from mmarl.framework.core.configs.configs import SeedConfig, DeviceConfig, EvalConfig


@dataclass
class HASACTrainAlgoConfig(BaseHASACAlgoConfig):
    """HASAC 训练算法配置（来自 handpicked 超参数）"""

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
            critic_lr=0.001,  # 关键差异：比 MAPPO/HAPPO 大
            hidden_sizes=[256, 256],  # 关键差异：更宽的网络
            final_activation_func="tanh",
        )
    )
    algo: SACParamConfig = field(
        default_factory=lambda: SACParamConfig(
            alpha=0.001,
            auto_alpha=False,
            batch_size=2000,  # 关键差异：比默认 1000 大
            buffer_size=1000000,
            n_step=5,  # 关键差异：比默认 20 小
            polyak=0.005,
            share_param=False,
            fixed_order=False,
        )
    )
    train: SACTrainConfig = field(
        default_factory=lambda: SACTrainConfig(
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
    """HASAC Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.HASAC
    env_cfg: SplitOutageEnvConfig = field(
        default_factory=lambda: SplitOutageEnvConfig(
            reward_mode="pettingzoo_original",
            baseline_compatible_obs=True,
        )
    )
    train_algo_cfg: HASACTrainAlgoConfig = field(default_factory=HASACTrainAlgoConfig)
    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
