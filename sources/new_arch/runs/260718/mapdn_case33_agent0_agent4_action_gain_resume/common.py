"""
MAPDN case33 agent0+4 动作放大 + load rise 场景续训共用配置。

设计：
- 训练/评估都固定在当前 agent0+4 动作放大 + load rise 场景
- 从之前 load_rise 续训的大模型继续训练
- 保持 baseline 输入维度：关闭暂态奖励与扩展观测
"""

from pathlib import Path
from dataclasses import dataclass, field

from mmarl.framework.core.configs.configs import (
    CheckpointConfig,
    EvalConfig,
    TrainConfig,
    WandbConfig,
)
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.customized_envs.mapdn_transient.overrides import LoadAddGridParams
from mmarl_custom.customized_envs.mapdn_transient_curriculum.exp_config import (
    MapdnCurriculumEvalEnvConfig,
    MapdnTransientCurriculumConfig,
    MapdnTransientCurriculumEnvConfig,
    MapdnTransientCurriculumTrainAlgoConfig,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides import (
    DisturbanceWindow,
    MapdnGridParams,
)


RESUME_CHECKPOINT = str(Path(__file__).resolve().parents[5] / 'sources/new_arch/results/260716/1601/58-045-mapdn/train/result/models')


def build_scene_playbooks() -> list[PlaybookSpec]:
    """固定当前 agent0+4 动作放大 + load rise 场景。"""
    window = DisturbanceWindow(trigger_step=60, restore_step=240)
    return [
        PlaybookSpec(
            name='load_add_case33_mild',
            impl_id='custom.mapdn.load_add_grid',
            params=LoadAddGridParams(
                num_groups=2,
                add_value_min=0.2,
                add_value_max=0.4,
                windows=[window],
                ramp_up_steps=20,
                hold_steps=160,
                ramp_down_steps=1,
            ),
        ),
        PlaybookSpec(
            name='agent0_outage_case33',
            impl_id='custom.mapdn.mapdn_grid',
            params=MapdnGridParams(
                num_load_groups=0,
                add_value_min=0.0,
                add_value_max=0.0,
                outage_agent_indices=[0],
                outage_reduction=-2.0,
                windows=[window],
            ),
        ),
        PlaybookSpec(
            name='agent4_outage_case33',
            impl_id='custom.mapdn.mapdn_grid',
            params=MapdnGridParams(
                num_load_groups=0,
                add_value_min=0.0,
                add_value_max=0.0,
                outage_agent_indices=[4],
                outage_reduction=-2.0,
                windows=[window],
            ),
        ),
    ]


class Case33ActionGainTrainEnvConfig(MapdnTransientCurriculumEnvConfig):
    """训练环境：固定当前复合工况。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = 'case33_3min_final'
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False
        self.playbook_specs = build_scene_playbooks()


class Case33ActionGainEvalEnvConfig(MapdnCurriculumEvalEnvConfig):
    """评估环境：与训练工况保持一致。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = 'case33_3min_final'
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False
        self.eval_playbook_specs = build_scene_playbooks()


@dataclass
class ResumeTrainAlgoConfig(MapdnTransientCurriculumTrainAlgoConfig):
    """续训算法配置。"""

    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=1_000_000,
            n_rollout_threads=20,
            episode_length=240,
        )
    )
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=1,
            eval_episodes=1,
        )
    )


@dataclass
class BaseResumeRunConfig(MapdnTransientCurriculumConfig):
    """当前复合工况续训基类。"""

    env_cfg: Case33ActionGainTrainEnvConfig = field(
        default_factory=Case33ActionGainTrainEnvConfig
    )
    eval_env_cfg: Case33ActionGainEvalEnvConfig = field(
        default_factory=Case33ActionGainEvalEnvConfig
    )
    train_algo_cfg: ResumeTrainAlgoConfig = field(
        default_factory=ResumeTrainAlgoConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=RESUME_CHECKPOINT)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=False,
            project='mmarl-mapdn',
            group='case33-agent0-agent4-action-gain-resume',
            tags=['mapdn', 'case33', 'action_gain', 'agent0', 'agent4', 'resume'],
            sync_tensorboard=False,
        )
    )
