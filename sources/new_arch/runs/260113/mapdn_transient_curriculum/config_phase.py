"""
MAPDN Transient Curriculum Phase Reward 配置

Phase Reward 版本：启用暂态奖励和扩展观测。
课程学习策略：
- 阶段 1 (0-1M)：无扰动 - 稳态学习
- 阶段 2 (1M-1.5M)：small 扰动（-1~0，减小负载）
- 阶段 3 (1.5M-2M)：large 扰动（0~1，增加负载）
- 阶段 4-9 (2M-3.2M)：每个 agent outage 各 20 万步
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.mapdn_transient_curriculum import (
    MapdnTransientCurriculumEnv,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.exp_config import (
    MapdnTransientCurriculumConfig,
    MapdnTransientCurriculumTrainAlgoConfig,
    MapdnTransientCurriculumEnvConfig,
    MapdnCurriculumEvalEnvConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.configs.configs import TrainConfig, SweepConfig


@dataclass
class PhaseRewardTrainAlgoConfig(MapdnTransientCurriculumTrainAlgoConfig):
    """Phase Reward 训练算法配置"""

    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=3_200_000,  # 课程学习到 3.2M 步
        )
    )


@dataclass
class RunConfig(MapdnTransientCurriculumConfig):
    """Phase Reward 运行配置（默认启用暂态奖励和扩展观测）"""

    train_algo_cfg: PhaseRewardTrainAlgoConfig = field(
        default_factory=PhaseRewardTrainAlgoConfig
    )
    env_cfg: MapdnTransientCurriculumEnvConfig = field(
        default_factory=lambda: MapdnTransientCurriculumEnvConfig(
            extended_obs_enabled=True,
        )
    )
    eval_env_cfg: MapdnCurriculumEvalEnvConfig = field(
        default_factory=lambda: MapdnCurriculumEvalEnvConfig(
            extended_obs_enabled=True,
        )
    )
    mode: RunMode = RunMode.TRAIN
    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="phase_sweep.yaml",
            n_agents=6,
            agent_delay=1,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MapdnTransientCurriculumEnv.run(cfg)


if __name__ == "__main__":
    main()
