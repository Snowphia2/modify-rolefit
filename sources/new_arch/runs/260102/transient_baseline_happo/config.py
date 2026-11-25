"""
MultiWalker 暂态 Baseline HAPPO 运行配置

使用原始 31 维观测 + Curriculum Learning（课程学习）+ HAPPO 算法。

HAPPO 与 MAPPO 的核心差异：
- share_param=False：每个 agent 独立参数
- fixed_order=False：agent 更新顺序不固定
- 使用异构 Actor-Critic 架构

运行命令：
    uv run -m sources.new_arch.runs.260102.transient_baseline_happo.config

命令行参数覆盖：
    # 修改 walker 数量
    uv run -m sources.new_arch.runs.260102.transient_baseline_happo.config env_cfg.n_walkers=4

    # 修改 gamma
    uv run -m sources.new_arch.runs.260102.transient_baseline_happo.config train_algo_cfg.algo.gamma=0.999

    # 评估模式
    uv run -m sources.new_arch.runs.260102.transient_baseline_happo.config mode=eval \
        checkpoint.from_experiment=transient_baseline_happo
"""

from dataclasses import dataclass, field
from typing import ClassVar
import hydra
from hydra.core.config_store import ConfigStore
from mmarl_custom.customized_envs.multiwalker_transient_baseline import (
    MultiWalkerTransientBaselineEnv,
    TransientBaselineRunConfig,
)
from mmarl.framework.core.configs.algo_configs import (
    BaseHAPPOAlgoConfig,
    BaseHAPPOEvalConfig,
    PPOParamConfig,
)
from mmarl.framework.core.configs.configs import (
    SeedConfig,
    DeviceConfig,
    TrainConfig,
    WandbConfig,
    SweepConfig,
)
from mmarl.framework.core import AlgoId


# ════════════════════════════════════════════════════════════════
# HAPPO 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class HAPPOAlgoConfig(BaseHAPPOAlgoConfig):
    """
    HAPPO 算法配置

    关键差异：
    - share_param=False：每个 agent 独立参数
    - fixed_order=False：agent 更新顺序不固定
    """

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=False,  # HAPPO 核心差异
            fixed_order=False,  # HAPPO 核心差异
        )
    )


@dataclass
class HAPPOTrainAlgoConfig(HAPPOAlgoConfig):
    """HAPPO 训练算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    train: TrainConfig = field(default_factory=lambda: TrainConfig())


@dataclass
class HAPPOEvalAlgoConfig(BaseHAPPOEvalConfig):
    """HAPPO 评估算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 运行配置
# ════════════════════════════════════════════════════════════════


@dataclass
class RunConfig(TransientBaselineRunConfig):
    """
    本次运行配置：HAPPO 版本

    覆写算法相关配置，使用 HAPPO 算法替代 MAPPO。

    使用嵌套结构，可以通过 Hydra 命令行覆盖任何字段：
    - mode=train
    - env_cfg.scenario=raw
    - env_cfg.max_cycles=1000
    - train_algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """

    # ════════════════════════════════════════════════════════════════
    # 覆写算法 ID：使用 HAPPO 而非 MAPPO
    # ════════════════════════════════════════════════════════════════
    _algo_id: ClassVar = AlgoId.HAPPO

    # ════════════════════════════════════════════════════════════════
    # 覆写算法配置：使用 HAPPO 配置类
    # ════════════════════════════════════════════════════════════════
    train_algo_cfg: HAPPOTrainAlgoConfig = field(
        default_factory=HAPPOTrainAlgoConfig
    )
    eval_algo_cfg: HAPPOEvalAlgoConfig = field(
        default_factory=HAPPOEvalAlgoConfig
    )

    # ════════════════════════════════════════════════════════════════
    # Wandb 配置：更新项目名称和标签
    # ════════════════════════════════════════════════════════════════
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-transient-baseline-happo",
            group="multiwalker",
            tags=["transient-baseline", "curriculum", "31dim-obs", "happo"],
            sync_tensorboard=True,
        )
    )

    # ════════════════════════════════════════════════════════════════
    # Sweep 配置：更新 sweep.yaml 路径
    # ════════════════════════════════════════════════════════════════
    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="sweep.yaml",
            n_agents=4,
            agent_delay=1,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    MultiWalkerTransientBaselineEnv.run(cfg)


if __name__ == "__main__":
    main()
