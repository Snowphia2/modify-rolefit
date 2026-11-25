"""
HAPPO Baseline 训练配置

MAPDN Transient 环境的 HAPPO 算法 baseline 配置。
"""

from dataclasses import dataclass, field
from typing import ClassVar
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.mapdn_transient import MapdnTransientEnv
from mmarl_custom.customized_envs.mapdn_transient.exp_config import (
    MapdnTransientConfig,
    MapdnTransientTrainAlgoConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import TrainConfig, SweepConfig


@dataclass
class HAPPOTrainAlgoConfig(MapdnTransientTrainAlgoConfig):
    """HAPPO 训练算法配置"""

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            share_param=False,  # HAPPO 关键差异：不共享参数
            fixed_order=False,  # HAPPO 关键差异：不固定顺序
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=1_000_000,
        )
    )


@dataclass
class RunConfig(MapdnTransientConfig):
    """HAPPO Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.HAPPO
    train_algo_cfg: HAPPOTrainAlgoConfig = field(
        default_factory=HAPPOTrainAlgoConfig
    )
    mode: RunMode = RunMode.TRAIN
    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="happo_sweep.yaml",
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
