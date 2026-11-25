"""
MAPDN case33 轻度负荷上升工况

目标：
- 使用 case33_3min_final
- 在自然工况基础上叠加固定窗口的轻度 load_add 扰动
- 继续复用现有 baseline checkpoint
- 只借用 transient env 的扰动能力，不改变 baseline 模型观测维度
"""

from pathlib import Path
from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.configs import CheckpointConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.customized_envs.mapdn_transient import MapdnTransientEnv
from mmarl_custom.customized_envs.mapdn_transient.exp_config import (
    MapdnTransientConfig,
    MapdnTransientEnvConfig,
    MapdnTransientEvalEnvConfig,
)
from mmarl_custom.customized_envs.mapdn_transient.overrides import (
    DisturbanceWindow,
    LoadAddGridParams,
)


BASELINE_CHECKPOINT = str(Path(__file__).resolve().parents[5] / "mmarl_models/mapdn_baseline_raw/models")


class Case33LoadRiseTrainEnvConfig(MapdnTransientEnvConfig):
    """训练环境配置占位：保持与评估环境同场景，但不启用额外观测和奖励。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False


class Case33LoadRiseEvalEnvConfig(MapdnTransientEvalEnvConfig):
    """固定 case33 轻度负荷上升工况。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scenario = "case33_3min_final"
        self.max_cycles = 240
        self.transient_reward_enabled = False
        self.extended_obs_enabled = False

        # 固定一个轻度负荷上升工况：
        # - 扰动从 step 60 开始
        # - 持续到 episode 结束
        # - add_value 固定为 0.2 Mvar
        self.eval_playbook_specs = [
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


@dataclass
class RunConfig(MapdnTransientConfig):
    """case33 轻度负荷上升 run 配置"""

    mode: RunMode = RunMode.EVAL

    env_cfg: Case33LoadRiseTrainEnvConfig = field(
        default_factory=Case33LoadRiseTrainEnvConfig
    )
    eval_env_cfg: Case33LoadRiseEvalEnvConfig = field(
        default_factory=Case33LoadRiseEvalEnvConfig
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
            group="case33-load-rise-baseline",
            tags=["mapdn", "case33", "load_rise", "baseline"],
            sync_tensorboard=False,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    MapdnTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
