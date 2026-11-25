"""从 medium 双故障模型继续训练，降低前进奖励并启用 stab_only_two_level。"""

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
    ContinuousEnvConfig,
    ContinuousEvalAlgoConfig,
    ContinuousEvalEnvConfig,
    ContinuousRunConfig,
    ContinuousTrainAlgoConfig,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.fixed_window_outage_playbook import (
    FixedWindowOutageEntry,
    FixedWindowOutageParams,
)

CHECKPOINT_PATH = (
    "/root/2512-mmarl/sources/new_arch/results/260704/1808/28-166-"
    "pettingzoo_mw/train/result/models"
)


def build_schedule_candidates() -> list[list[FixedWindowOutageEntry]]:
    """构造 medium 双故障的错峰 pair 场景。"""
    ordered_pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)]
    return [
        [
            FixedWindowOutageEntry(
                walker_idx=first_idx,
                trigger_step=200,
                restore_step=500,
                outage_reduction=0.2,
            ),
            FixedWindowOutageEntry(
                walker_idx=second_idx,
                trigger_step=260,
                restore_step=560,
                outage_reduction=0.5,
            ),
        ]
        for first_idx, second_idx in ordered_pairs
    ]


@dataclass
class TrainEnvConfig(ContinuousEnvConfig):
    """训练环境：medium 双故障场景，强调稳定性。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3
        self.forward_reward = 0.5
        self.baseline_compatible_obs = True
        self.reward_mode = "stab_only_two_level"
        self.terrain_roughness = 2.0
        self.playbook_specs = [
            PlaybookSpec(
                name="random_pair_staggered_double_outage_medium",
                impl_id="custom.continuous.fixed_outage",
                params=FixedWindowOutageParams(
                    outage_schedule_candidates=build_schedule_candidates()
                ),
            )
        ]


@dataclass
class EvalEnvConfig(ContinuousEvalEnvConfig):
    """评估环境：与训练保持同一场景。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3
        self.forward_reward = 0.5
        self.baseline_compatible_obs = True
        self.reward_mode = "stab_only_two_level"
        self.terrain_roughness = 2.0
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="random_pair_staggered_double_outage_medium_eval",
                impl_id="custom.continuous.fixed_outage",
                params=FixedWindowOutageParams(
                    outage_schedule_candidates=build_schedule_candidates()
                ),
            )
        ]


@dataclass
class TrainAlgoConfig(ContinuousTrainAlgoConfig):
    """续训算法配置：贴近当前 medium 双故障模型。"""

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
class EvalAlgoConfig(ContinuousEvalAlgoConfig):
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
    """medium 双故障模型的稳定性增强续训配置。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    env_cfg: TrainEnvConfig = field(default_factory=TrainEnvConfig)
    eval_env_cfg: EvalEnvConfig = field(default_factory=EvalEnvConfig)
    train_algo_cfg: TrainAlgoConfig = field(default_factory=TrainAlgoConfig)
    eval_algo_cfg: EvalAlgoConfig = field(default_factory=EvalAlgoConfig)
    mode: RunMode = RunMode.TRAIN
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=CHECKPOINT_PATH)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-fault-adaptation",
            group="multiwalker-medium-forward-reward-05-stab-only",
            tags=[
                "medium-init",
                "random-pair",
                "staggered",
                "0.2-0.5",
                "forward-reward-0.5",
                "stab-only-two-level",
            ],
            sync_tensorboard=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
