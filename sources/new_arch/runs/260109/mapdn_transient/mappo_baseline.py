"""
MAPPO Baseline 训练配置

MAPDN Transient 环境的 MAPPO 算法 baseline 配置。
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
from mmarl.framework.core.configs.configs import TrainConfig, SweepConfig


@dataclass
class MAPPOTrainAlgoConfig(MapdnTransientTrainAlgoConfig):
    """MAPPO 训练算法配置"""

    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=1_000_000,
        )
    )


@dataclass
class RunConfig(MapdnTransientConfig):
    """MAPPO Baseline 运行配置"""

    _algo_id: ClassVar = AlgoId.MAPPO
    train_algo_cfg: MAPPOTrainAlgoConfig = field(default_factory=MAPPOTrainAlgoConfig)
    mode: RunMode = RunMode.TRAIN
    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="mappo_sweep.yaml",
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
