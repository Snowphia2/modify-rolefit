"""
HASAC Baseline 训练配置

MAPDN Transient 环境的 HASAC 算法 baseline 配置。
"""

from dataclasses import dataclass, field
from typing import ClassVar
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.mapdn_transient import MapdnTransientEnv
from mmarl_custom.customized_envs.mapdn_transient.exp_config import (
    MapdnTransientConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import (
    BaseHASACAlgoConfig,
    SACParamConfig,
    SACModelConfig,
    SACTrainConfig,
)
from mmarl.framework.core.configs.configs import SeedConfig, DeviceConfig, EvalConfig, SweepConfig


@dataclass
class HASACTrainAlgoConfig(BaseHASACAlgoConfig):
    """HASAC 训练算法配置"""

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
    algo: SACParamConfig = field(
        default_factory=lambda: SACParamConfig(
            alpha=0.001,
            auto_alpha=False,
            batch_size=2000,
            buffer_size=1000000,
            n_step=5,
            polyak=0.005,
            share_param=False,
            fixed_order=False,
        )
    )
    train: SACTrainConfig = field(
        default_factory=lambda: SACTrainConfig(
            num_env_steps=1_000_000,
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
class RunConfig(MapdnTransientConfig):
    """HASAC Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.HASAC
    train_algo_cfg: HASACTrainAlgoConfig = field(
        default_factory=HASACTrainAlgoConfig
    )
    mode: RunMode = RunMode.TRAIN
    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="hasac_sweep.yaml",
            n_agents=4,
            agent_delay=1,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MapdnTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
