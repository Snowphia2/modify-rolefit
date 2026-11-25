"""从随机单故障模型继续训练带责任惩罚的随机双 walker 故障策略。"""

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
    FixedWindowOutageParams,
)


CHECKPOINT_PATH = (
    "/root/2512-mmarl/sources/new_arch/results/260702/1944/49-166-"
    "pettingzoo_mw/train/result/models"
)


@dataclass
class ResponsibilityFaultTrainEnvConfig(ContinuousEnvConfig):
    """训练环境：随机双故障，并惩罚长期整个人离开 package 的 walker。"""

    outage_reduction: float = 0.3
    trigger_step: int = 200
    restore_step: int = 500
    walker_indices: list[int] = field(default_factory=lambda: [0, 1, 2])
    randomize_count: int = 2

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
        self.responsibility_penalty_enabled = True
        self.responsibility_penalty_value = 0.2
        self.responsibility_grace_steps = 10
        self.responsibility_margin_ratio = 0.0

        self.playbook_specs = [
            PlaybookSpec(
                name="random_double_outage_with_responsibility",
                impl_id="custom.continuous.fixed_outage",
                params=FixedWindowOutageParams(
                    trigger_step=self.trigger_step,
                    restore_step=self.restore_step,
                    outage_reduction=self.outage_reduction,
                    outage_walker_idx=None,
                    randomize_walker=True,
                    randomize_count=self.randomize_count,
                    walker_indices=self.walker_indices,
                ),
            )
        ]


@dataclass
class ResponsibilityFaultEvalEnvConfig(ContinuousEvalEnvConfig):
    """评估环境：与训练保持同一随机双故障和责任惩罚协议。"""

    outage_reduction: float = 0.3
    trigger_step: int = 200
    restore_step: int = 500
    walker_indices: list[int] = field(default_factory=lambda: [0, 1, 2])
    randomize_count: int = 2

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
        self.responsibility_penalty_enabled = True
        self.responsibility_penalty_value = 0.2
        self.responsibility_grace_steps = 10
        self.responsibility_margin_ratio = 0.0

        self.eval_playbook_specs = [
            PlaybookSpec(
                name="random_double_outage_with_responsibility_eval",
                impl_id="custom.continuous.fixed_outage",
                params=FixedWindowOutageParams(
                    trigger_step=self.trigger_step,
                    restore_step=self.restore_step,
                    outage_reduction=self.outage_reduction,
                    outage_walker_idx=None,
                    randomize_walker=True,
                    randomize_count=self.randomize_count,
                    walker_indices=self.walker_indices,
                ),
            )
        ]


@dataclass
class ResponsibilityFaultTrainAlgoConfig(ContinuousTrainAlgoConfig):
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
class ResponsibilityFaultEvalAlgoConfig(ContinuousEvalAlgoConfig):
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
    """随机单故障 checkpoint 初始化的随机双故障 + 责任惩罚续训配置。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    env_cfg: ResponsibilityFaultTrainEnvConfig = field(
        default_factory=ResponsibilityFaultTrainEnvConfig
    )
    eval_env_cfg: ResponsibilityFaultEvalEnvConfig = field(
        default_factory=ResponsibilityFaultEvalEnvConfig
    )
    train_algo_cfg: ResponsibilityFaultTrainAlgoConfig = field(
        default_factory=ResponsibilityFaultTrainAlgoConfig
    )
    eval_algo_cfg: ResponsibilityFaultEvalAlgoConfig = field(
        default_factory=ResponsibilityFaultEvalAlgoConfig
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
            group="multiwalker-random-double-outage-responsibility",
            tags=[
                "random-single-init",
                "fault-adaptation",
                "random-double",
                "responsibility",
                "0.3",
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
