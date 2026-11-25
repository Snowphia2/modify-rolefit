"""
MAPDN case33 agent5 无功上限降额 + load rise 复合工况

目标：
- 使用 case33_3min_final
- 固定 agent 5 的可用无功上限降额
- 叠加更强的 load_add 扰动，形成真正更硬的第三工况
- 继续复用现有 baseline checkpoint
- 保持 baseline 模型观测维度：关闭暂态奖励与扩展观测
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.configs import CheckpointConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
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
    MapdnGridEntry,
    MapdnGridParams,
)


BASELINE_CHECKPOINT = "/root/2512-mmarl/mmarl_models/mapdn_baseline_raw/models"


class Case33Agent5QLimitLoadRiseTrainEnvConfig(MapdnTransientCurriculumEnvConfig):
    """训练环境占位：保持与评估环境相同的基础场景和观测设定。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False


class Case33Agent5QLimitLoadRiseEvalEnvConfig(MapdnCurriculumEvalEnvConfig):
    """固定 case33 的 agent5 无功上限降额 + heavy load rise 复合工况。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False

        window = DisturbanceWindow(trigger_step=60, restore_step=240)
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="agent5_q_limit_load_rise_case33",
                impl_id="custom.mapdn.mapdn_grid",
                params=MapdnGridParams(
                    num_load_groups=0,
                    add_value_min=0.0,
                    add_value_max=0.0,
                    outage_agent_indices=[],
                    q_limit_agent_indices=[],
                    custom_entries=[
                        MapdnGridEntry(
                            load_add_value=0.4,
                            outage_agent_idx=None,
                            outage_reduction=None,
                            q_limit_agent_idx=5,
                            q_limit_reduction=0.8,
                        )
                    ],
                    windows=[window],
                    ramp_up_steps=20,
                    hold_steps=160,
                    ramp_down_steps=1,
                ),
            ),
        ]


@dataclass
class RunConfig(MapdnTransientCurriculumConfig):
    """case33 agent5 q-limit derate + load rise run 配置。"""

    mode: RunMode = RunMode.EVAL

    env_cfg: Case33Agent5QLimitLoadRiseTrainEnvConfig = field(
        default_factory=Case33Agent5QLimitLoadRiseTrainEnvConfig
    )
    eval_env_cfg: Case33Agent5QLimitLoadRiseEvalEnvConfig = field(
        default_factory=Case33Agent5QLimitLoadRiseEvalEnvConfig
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
            group="case33-agent5-q-limit-load-rise-baseline",
            tags=["mapdn", "case33", "q_limit", "agent5", "load_rise", "baseline"],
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
