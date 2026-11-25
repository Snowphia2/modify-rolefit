"""
基于 baseline_normal 的顺序单故障 render。

需求：
- 使用 baseline_normal checkpoint
- 保持原始 reward + baseline 兼容观测
- episode 长度 1000
- 第 200 步触发故障，第 500 步恢复
- 依次渲染 walker 0 -> walker 1 -> walker 2
- 不循环回去，因此 render_episodes=3
- 支持命令行覆盖故障强度
"""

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
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_grid_playbook import (
    ContinuousGridParams,
    DisturbanceWindow,
)


@dataclass
class SequentialOutageEvalEnvConfig(ContinuousEvalEnvConfig):
    """Render 用评估环境：只测 3 个顺序单 walker 故障。"""

    outage_reduction: float = 0.8
    outage_walker_indices: list[int] = field(default_factory=lambda: [0, 1, 2])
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
                name="sequential_outage_render",
                impl_id="custom.continuous.grid",
                params=ContinuousGridParams(
                    num_weight_groups=0,
                    outage_walker_indices=self.outage_walker_indices,
                    outage_reduction=self.outage_reduction,
                    windows=[
                        DisturbanceWindow(
                            trigger_step=self.trigger_step,
                            restore_step=self.restore_step,
                        ),
                    ],
                ),
            )
        ]


@dataclass
class SequentialOutageEvalAlgoConfig(ContinuousEvalAlgoConfig):
    """Render 用算法配置：串行渲染 3 个 episode。"""

    render: RenderConfig = field(
        default_factory=lambda: RenderConfig(
            use_render=True,
            render_episodes=3,
            n_render_threads=1,
        )
    )


@dataclass
class RunConfig(ContinuousRunConfig):
    """baseline_normal 顺序单故障 render 配置。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    eval_env_cfg: SequentialOutageEvalEnvConfig = field(
        default_factory=SequentialOutageEvalEnvConfig
    )
    eval_algo_cfg: SequentialOutageEvalAlgoConfig = field(
        default_factory=SequentialOutageEvalAlgoConfig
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
            group="multiwalker-sequential-outage-render",
            tags=["render", "baseline-normal", "outage", "sequential"],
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
