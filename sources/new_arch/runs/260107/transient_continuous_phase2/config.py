"""
MultiWalker 连续暂态环境 - 阶段2后续训练

基于 260106/1042 checkpoint，继续训练 20M 步：
- 阶段 1：0-10M 步，Weight 扰动 [0.2, 2.0]
- 阶段 2：10M-20M 步，Outage 扰动 (80%)
"""

from dataclasses import dataclass, field
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.multiwalker_transient_continuous import (
    MultiWalkerTransientContinuousEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    ContinuousRunConfig,
    ContinuousEnvConfig,
    ContinuousTrainAlgoConfig,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_curriculum_playbook import (
    ContinuousCurriculumParams,
    ContinuousStageParams,
    ContinuousEventType,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.configs.configs import (
    CheckpointConfig,
    TrainConfig,
    SeedConfig,
    DeviceConfig,
)
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core.configs.algo_configs import PPOParamConfig, ModelConfig


class Phase2EnvConfig(ContinuousEnvConfig):
    """阶段2环境配置：Weight + Outage 扰动"""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.playbook_specs = [
            PlaybookSpec(
                name="continuous_curriculum",
                impl_id="custom.continuous.curriculum",
                params=ContinuousCurriculumParams(
                    stages=[
                        ContinuousStageParams(
                            start_step=2_000_000,
                            end_step=10_000_000,
                            event_type=ContinuousEventType.WEIGHT_CHANGE,
                            trigger_prob=0.004,
                        ),
                        ContinuousStageParams(
                            start_step=10_000_000,
                            end_step=20_000_000,
                            event_type=ContinuousEventType.OUTAGE,
                            trigger_prob=0.004,
                        ),
                    ],
                    min_trigger_step=200,
                    disturbance_duration=300,
                    weight_min=0.2,
                    weight_max=2.0,
                    outage_reduction=0.8,
                ),
            ),
        ]


@dataclass
class Phase2TrainAlgoConfig(ContinuousTrainAlgoConfig):
    """训练算法配置：复用原 checkpoint 的超参数"""

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.995,  # 关键：原训练使用 0.995
            share_param=True,
            fixed_order=True,
            entropy_coef=0.01,
            ppo_epoch=2,
            critic_epoch=5,
            actor_num_mini_batch=1,
        )
    )
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.01,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=20_000_000,  # 20M 步
            n_rollout_threads=20,
            episode_length=1000,
        )
    )
    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(cuda=False, cuda_deterministic=False)
    )


@dataclass
class RunConfig(ContinuousRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN
    env_cfg: Phase2EnvConfig = field(default_factory=Phase2EnvConfig)  # type: ignore[assignment]
    train_algo_cfg: Phase2TrainAlgoConfig = field(  # type: ignore[assignment]
        default_factory=Phase2TrainAlgoConfig
    )

    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            path="/root/proj/2507-multiwalker-harl/sources/new_arch/runs/260105/transient_continuous_ablation/logs/260106/1042/41-951-pettingzoo_mw/train/results/models",
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
