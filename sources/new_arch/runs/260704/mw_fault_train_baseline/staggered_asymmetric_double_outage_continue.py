"""从随机单故障模型继续训练错峰异构双故障策略。"""

from dataclasses import dataclass, field
from typing import ClassVar

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import (
    CheckpointConfig,
    EvalConfig,
    ModelConfig,
    TrainConfig,
    WandbConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.customized_envs.multiwalker_transient_continuous import (
    MultiWalkerTransientContinuousEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    ContinuousEvalAlgoConfig,
    ContinuousEvalEnvConfig,
    ContinuousEnvConfig,
    ContinuousRunConfig,
    ContinuousTrainAlgoConfig,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.fixed_window_outage_playbook import (
    FixedWindowOutageEntry,
    FixedWindowOutageParams,
)


CHECKPOINT_PATH = (
    "/root/2512-mmarl/sources/new_arch/results/260702/1944/49-166-"
    "pettingzoo_mw/train/result/models"
)


@dataclass
class StaggeredAsymmetricFaultTrainEnvConfig(ContinuousEnvConfig):
    """训练环境：错峰双故障，先轻后重。"""

    first_walker_idx: int = 1
    second_walker_idx: int = 2
    first_trigger_step: int = 200
    first_restore_step: int = 500
    second_trigger_step: int = 260
    second_restore_step: int = 560
    first_outage_reduction: float = 0.2
    second_outage_reduction: float = 0.4

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3
        self.baseline_compatible_obs = True
        self.reward_mode = "pettingzoo_original"
        self.terrain_roughness = 2.0

        self.playbook_specs = [
            PlaybookSpec(
                name="staggered_asymmetric_double_outage",
                impl_id="custom.continuous.fixed_outage",
                params=FixedWindowOutageParams(
                    outage_schedule=[
                        FixedWindowOutageEntry(
                            walker_idx=self.first_walker_idx,
                            trigger_step=self.first_trigger_step,
                            restore_step=self.first_restore_step,
                            outage_reduction=self.first_outage_reduction,
                        ),
                        FixedWindowOutageEntry(
                            walker_idx=self.second_walker_idx,
                            trigger_step=self.second_trigger_step,
                            restore_step=self.second_restore_step,
                            outage_reduction=self.second_outage_reduction,
                        ),
                    ]
                ),
            )
        ]


@dataclass
class StaggeredAsymmetricFaultEvalEnvConfig(ContinuousEvalEnvConfig):
    """评估环境：与训练保持同一错峰异构故障协议。"""

    first_walker_idx: int = 1
    second_walker_idx: int = 2
    first_trigger_step: int = 200
    first_restore_step: int = 500
    second_trigger_step: int = 260
    second_restore_step: int = 560
    first_outage_reduction: float = 0.2
    second_outage_reduction: float = 0.4

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3
        self.baseline_compatible_obs = True
        self.reward_mode = "pettingzoo_original"
        self.terrain_roughness = 2.0

        self.eval_playbook_specs = [
            PlaybookSpec(
                name="staggered_asymmetric_double_outage_eval",
                impl_id="custom.continuous.fixed_outage",
                params=FixedWindowOutageParams(
                    outage_schedule=[
                        FixedWindowOutageEntry(
                            walker_idx=self.first_walker_idx,
                            trigger_step=self.first_trigger_step,
                            restore_step=self.first_restore_step,
                            outage_reduction=self.first_outage_reduction,
                        ),
                        FixedWindowOutageEntry(
                            walker_idx=self.second_walker_idx,
                            trigger_step=self.second_trigger_step,
                            restore_step=self.second_restore_step,
                            outage_reduction=self.second_outage_reduction,
                        ),
                    ]
                ),
            )
        ]


@dataclass
class StaggeredAsymmetricFaultTrainAlgoConfig(ContinuousTrainAlgoConfig):
    """续训算法配置：贴近随机单故障模型。"""

    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.0001,
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
        )
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            ppo_epoch=5,
            critic_epoch=5,
            actor_num_mini_batch=4,
            share_param=True,
            fixed_order=True,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=20_000_000,
            n_rollout_threads=20,
            episode_length=1000,
            eval_interval=20,
        )
    )


@dataclass
class StaggeredAsymmetricFaultEvalAlgoConfig(ContinuousEvalAlgoConfig):
    """评估配置：训练期间尽量轻。"""

    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=False,
            n_eval_rollout_threads=4,
            eval_episodes=4,
        )
    )


@dataclass
class RunConfig(ContinuousRunConfig):
    """随机单故障 checkpoint 初始化的错峰异构双故障续训配置。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    env_cfg: StaggeredAsymmetricFaultTrainEnvConfig = field(
        default_factory=StaggeredAsymmetricFaultTrainEnvConfig
    )
    eval_env_cfg: StaggeredAsymmetricFaultEvalEnvConfig = field(
        default_factory=StaggeredAsymmetricFaultEvalEnvConfig
    )
    train_algo_cfg: StaggeredAsymmetricFaultTrainAlgoConfig = field(
        default_factory=StaggeredAsymmetricFaultTrainAlgoConfig
    )
    eval_algo_cfg: StaggeredAsymmetricFaultEvalAlgoConfig = field(
        default_factory=StaggeredAsymmetricFaultEvalAlgoConfig
    )
    mode: RunMode = RunMode.TRAIN
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            path=CHECKPOINT_PATH,
        )
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-fault-adaptation",
            group="multiwalker-staggered-asymmetric-double-outage",
            tags=[
                "random-single-init",
                "fault-adaptation",
                "staggered",
                "asymmetric",
                "0.2-0.4",
            ],
            sync_tensorboard=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数。"""
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
