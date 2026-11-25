"""
gamma999 默认配置

提供统一的配置类，用于 Hydra 和转换为 ExperimentConfig。
"""

from dataclasses import dataclass, field
from typing import Any
from mmarl.framework.core.configs.algo_configs import BaseMAPPOAlgoConfig, PPOParamConfig
from mmarl.framework.core.configs.configs import (
    SeedConfig,
    DeviceConfig,
    TrainConfig,
    EvalConfig,
    WandbConfig,
    CheckpointConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class Gamma999EnvConfig(MultiWalkerEnvConfig):
    """
    gamma999 环境配置

    使用 custom 环境，配置全程 terrain 地形。
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        # 基础配置
        self.scenario = "default"
        self.terrain_length = 600
        self.max_cycles = 500
        self.n_walkers = 3

        # 使用默认 Metrics（调用基类方法）
        self.metric_cfgs = self.get_default_metric_specs()

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        覆写父类方法，添加 terrain_config 配置。
        """
        # 调用父类方法获取基础 env_args
        env_args = super().to_harl_env_args()

        # 添加 terrain_config：全程 terrain 类型
        env_args["terrain_config"] = [{"type": "terrain", "length": 600}]

        return env_args


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class Gamma999AlgoConfig(BaseMAPPOAlgoConfig):
    """
    gamma999 算法配置

    继承 BaseMAPPOAlgoConfig，设置 gamma=0.999。
    """

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.999,  # 关键修改：从默认的 0.99 改为 0.999
            share_param=True,
            fixed_order=True,
        )
    )


@dataclass
class Gamma999TrainAlgoConfig(Gamma999AlgoConfig):
    """训练算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    train: TrainConfig = field(default_factory=lambda: TrainConfig())


@dataclass
class Gamma999EvalAlgoConfig(Gamma999AlgoConfig):
    """评估算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    eval: EvalConfig = field(default_factory=lambda: EvalConfig())


# ════════════════════════════════════════════════════════════════
# Hydra 配置类（使用嵌套结构）
# ════════════════════════════════════════════════════════════════


@dataclass
class Gamma999Config(HydraRunConfig):
    """
    gamma999 默认配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    可以直接嵌套使用 env_cfg 和 algo_cfg，符合 Hydra 最佳实践。

    命令行覆盖示例：
    - env_cfg.scenario=raw
    - algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    # 环境配置（嵌套，使用 dataclass 版本）
    env_cfg: Gamma999EnvConfig = field(default_factory=Gamma999EnvConfig)

    # 算法配置（嵌套，直接存储 Train/Eval 实例）
    train_algo_cfg: Gamma999TrainAlgoConfig = field(
        default_factory=Gamma999TrainAlgoConfig
    )
    eval_algo_cfg: Gamma999EvalAlgoConfig = field(
        default_factory=Gamma999EvalAlgoConfig
    )

    # Wandb 配置（嵌套）
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-basin-of-attraction",
            group="demo",
            tags=["basin_test"],
            sync_tensorboard=True,
        )
    )

    # Checkpoint 配置（eval/render 使用）
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            from_experiment=None,
            path=None,
        )
    )

    # to_experiment() 使用父类默认实现，无需覆写


# ════════════════════════════════════════════════════════════════
# 辅助配置（用于 entrypoint.py）
# ════════════════════════════════════════════════════════════════

wandb_cfg = WandbConfig(
    enabled=True,
    project="mmarl-basin-of-attraction",
    group="demo",
    tags=["basin_test"],
    sync_tensorboard=True,
)

checkpoint_cfg = CheckpointConfig(
    from_experiment=None,  # 由 runs/config.py 覆盖
)
