"""
MAPDN case33 agent5 outage + load rise 复合工况

目标：
- 使用 case33_3min_final
- 固定 agent 5 outage
- 叠加轻度 load_add 扰动，提高场景难度
- 继续复用现有 baseline checkpoint
- 保持 baseline 模型观测维度：关闭暂态奖励与扩展观测
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.configs import CheckpointConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.customized_envs.mapdn_transient.overrides import LoadAddGridParams
from mmarl_custom.customized_envs.mapdn_transient_curriculum import (
    MapdnTransientCurriculumEnv,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.exp_config import (
    MapdnCurriculumEvalEnvConfig,
    MapdnTransientCurriculumConfig,
    MapdnTransientCurriculumEnvConfig,
)
from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides import (
    DisturbanceWindow,
    MapdnGridParams,
)


BASELINE_CHECKPOINT = "/root/2512-mmarl/mmarl_models/mapdn_baseline_raw/models"


class Case33Agent5OutageLoadRiseTrainEnvConfig(MapdnTransientCurriculumEnvConfig):
    """训练环境占位：保持与评估环境相同的基础场景和观测设定。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False


class Case33Agent5OutageLoadRiseEvalEnvConfig(MapdnCurriculumEvalEnvConfig):
    """固定 case33 的 agent 5 outage + mild load rise 复合工况。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False

        window = DisturbanceWindow(trigger_step=60, restore_step=240)
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="load_add_case33_mild",
                impl_id="custom.mapdn.load_add_grid",
                params=LoadAddGridParams(
                    num_groups=2,
                    add_value_min=0.2,
                    add_value_max=0.2,
                    windows=[window],
                    ramp_up_steps=20,
                    hold_steps=160,
                    ramp_down_steps=1,
                ),
            ),
            PlaybookSpec(
                name="agent5_outage_case33",
                impl_id="custom.mapdn.mapdn_grid",
                params=MapdnGridParams(
                    num_load_groups=0,
                    add_value_min=0.0,
                    add_value_max=0.0,
                    outage_agent_indices=[5],
                    outage_reduction=0.8,
                    windows=[window],
                ),
            ),
        ]


@dataclass
class RunConfig(MapdnTransientCurriculumConfig):
    """case33 agent5 outage + load rise run 配置。"""

    mode: RunMode = RunMode.EVAL

    env_cfg: Case33Agent5OutageLoadRiseTrainEnvConfig = field(
        default_factory=Case33Agent5OutageLoadRiseTrainEnvConfig
    )
    eval_env_cfg: Case33Agent5OutageLoadRiseEvalEnvConfig = field(
        default_factory=Case33Agent5OutageLoadRiseEvalEnvConfig
    )

    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            path=BASELINE_CHECKPOINT,
        )
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=False,
            project="mmarl-mapdn",
            group="case33-agent5-outage-load-rise-baseline",
            tags=["mapdn", "case33", "outage", "agent5", "load_rise", "baseline"],
            sync_tensorboard=False,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行。"""
    MapdnTransientCurriculumEnv.run(cfg)


if __name__ == "__main__":
    main()
