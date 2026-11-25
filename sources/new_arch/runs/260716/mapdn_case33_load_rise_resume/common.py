"""
MAPDN case33 轻度负荷上升场景续训共用配置。

设计：
- 训练/评估都固定在同一个 load_rise 工况
- 从现有 baseline checkpoint 续训
- 只借用 transient env 的扰动能力，不改变 baseline 模型输入维度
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
from mmarl_custom.customized_envs.mapdn_transient.exp_config import (
    MapdnTransientConfig,
    MapdnTransientEnvConfig,
    MapdnTransientEvalEnvConfig,
    MapdnTransientTrainAlgoConfig,
)
from mmarl_custom.customized_envs.mapdn_transient.overrides import (
    DisturbanceWindow,
    LoadAddGridParams,
)


BASELINE_CHECKPOINT = str(Path(__file__).resolve().parents[5] / "mmarl_models/mapdn_baseline_raw/models")


def build_load_rise_playbook() -> list[PlaybookSpec]:
    """固定 case33 轻度负荷上升工况。"""
    return [
        PlaybookSpec(
            name="load_add_case33_mild",
            impl_id="custom.mapdn.load_add_grid",
            params=LoadAddGridParams(
                num_groups=2,
                add_value_min=0.2,
                add_value_max=0.2,
                windows=[DisturbanceWindow(trigger_step=60, restore_step=240)],
                ramp_up_steps=20,
                hold_steps=160,
                ramp_down_steps=1,
            ),
        ),
    ]


class Case33LoadRiseTrainEnvConfig(MapdnTransientEnvConfig):
    """训练环境：固定为 case33 轻度负荷上升工况。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False
        self.playbook_specs = build_load_rise_playbook()


class Case33LoadRiseEvalEnvConfig(MapdnTransientEvalEnvConfig):
    """评估环境：与训练工况保持一致。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False
        self.eval_playbook_specs = build_load_rise_playbook()


@dataclass
class ResumeTrainAlgoConfig(MapdnTransientTrainAlgoConfig):
    """续训算法配置：保持 baseline 结构，只缩短训练步数。"""

    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=500_000,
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
class BaseResumeRunConfig(MapdnTransientConfig):
    """case33 轻度负荷上升场景续训基类。"""

    env_cfg: Case33LoadRiseTrainEnvConfig = field(
        default_factory=Case33LoadRiseTrainEnvConfig
    )
    eval_env_cfg: Case33LoadRiseEvalEnvConfig = field(
        default_factory=Case33LoadRiseEvalEnvConfig
    )
    train_algo_cfg: ResumeTrainAlgoConfig = field(
        default_factory=ResumeTrainAlgoConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=BASELINE_CHECKPOINT)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=False,
            project="mmarl-mapdn",
            group="case33-load-rise-resume",
            tags=["mapdn", "case33", "load_rise", "resume"],
            sync_tensorboard=False,
        )
    )
