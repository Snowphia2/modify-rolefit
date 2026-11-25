"""
MAPDN Transient 1M Phase Reward 配置

Phase Reward 版本：启用暂态奖励和扩展观测。
课程学习策略：
- 阶段 1 (0-1M)：无扰动 - 稳态学习
- 阶段 2 (1M-1.5M)：小扰动 (add_value: 0.0~0.5 Mvar)
- 阶段 3 (1.5M-2M)：大扰动 (add_value: 0.5~1.0 Mvar)
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.mapdn_transient import MapdnTransientEnv
from mmarl_custom.customized_envs.mapdn_transient.exp_config import (
    MapdnTransient1mConfig,
    MapdnTransientTrainAlgoConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.configs.configs import TrainConfig


@dataclass
class PhaseRewardTrainAlgoConfig(MapdnTransientTrainAlgoConfig):
    """Phase Reward 训练算法配置"""

    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=2_000_000,
        )
    )


@dataclass
class RunConfig(MapdnTransient1mConfig):
    """Phase Reward 运行配置（默认启用暂态奖励和扩展观测）"""

    train_algo_cfg: PhaseRewardTrainAlgoConfig = field(
        default_factory=PhaseRewardTrainAlgoConfig
    )
    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MapdnTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
