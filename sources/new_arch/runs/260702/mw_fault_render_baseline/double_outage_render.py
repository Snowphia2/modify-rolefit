"""基于 baseline_normal 的指定双 walker 故障 render。"""

from dataclasses import dataclass, field
from typing import ClassVar

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.configs import (
    CheckpointConfig,
    RenderConfig,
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
    ContinuousRunConfig,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.fixed_window_outage_playbook import (
    FixedWindowOutageParams,
)


@dataclass
class DoubleOutageEvalEnvConfig(ContinuousEvalEnvConfig):
    """Render 用评估环境：指定两个 walker 同时故障。"""

    outage_reduction: float = 0.3
    outage_walker_indices: list[int] = field(default_factory=lambda: [1, 2])
    trigger_step: int = 200
    restore_step: int = 500

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3
        self.baseline_compatible_obs = True
        self.reward_mode = "pettingzoo_original"

        self.eval_playbook_specs = [
            PlaybookSpec(
                name="double_outage_render",
                impl_id="custom.continuous.fixed_outage",
                params=FixedWindowOutageParams(
                    trigger_step=self.trigger_step,
                    restore_step=self.restore_step,
                    outage_reduction=self.outage_reduction,
                    outage_walker_indices=self.outage_walker_indices,
                    randomize_walker=False,
                ),
            )
        ]


@dataclass
class DoubleOutageEvalAlgoConfig(ContinuousEvalAlgoConfig):
    """Render 用算法配置。"""

    render: RenderConfig = field(
        default_factory=lambda: RenderConfig(
            use_render=True,
            render_episodes=5,
            n_render_threads=1,
        )
    )


@dataclass
class RunConfig(ContinuousRunConfig):
    """baseline_normal 指定双故障 render 配置。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    eval_env_cfg: DoubleOutageEvalEnvConfig = field(
        default_factory=DoubleOutageEvalEnvConfig
    )
    eval_algo_cfg: DoubleOutageEvalAlgoConfig = field(
        default_factory=DoubleOutageEvalAlgoConfig
    )
    mode: RunMode = RunMode.RENDER
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            path="/root/2512-mmarl/mmarl_models/baseline_normal/models",
        )
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=False,
            project="mmarl-transient-continuous",
            group="multiwalker-double-outage-render",
            tags=["render", "baseline-normal", "double-outage"],
            sync_tensorboard=False,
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
