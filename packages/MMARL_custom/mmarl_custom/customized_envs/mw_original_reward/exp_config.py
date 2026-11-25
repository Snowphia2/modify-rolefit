"""
MultiWalker 原版 Reward 环境配置

使用原版 PettingZoo MultiWalker 的 reward 设计。
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar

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
from mmarl.framework.core import EnvId, AlgoId
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class MWOriginalRewardEnvConfig(MultiWalkerEnvConfig):
    """
    MultiWalker 原版 Reward 环境配置

    使用原版 reward 设计，无额外奖励项。
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        # 基础配置
        self.scenario = "raw"
        self.terrain_length = 600
        self.max_cycles = 500
        self.n_walkers = 3

        # 使用默认 Metrics（调用基类方法）
        self.metric_cfgs = self.get_default_metric_specs()


class MWOriginalRewardEvalEnvConfig(MultiWalkerEnvConfig):
    """
    MultiWalker 原版 Reward 环境评估配置

    与训练配置相同。
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        # 基础配置
        self.scenario = "raw"
        self.terrain_length = 600
        self.max_cycles = 500
        self.n_walkers = 3

        # Eval 不使用 Playbook
        self.metric_cfgs = self.get_default_metric_specs()


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class MWOriginalRewardAlgoConfig(BaseMAPPOAlgoConfig):
    """原版 Reward 算法配置"""

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=True,
            fixed_order=True,
        )
    )


@dataclass
class MWOriginalRewardTrainAlgoConfig(MWOriginalRewardAlgoConfig):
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
class MWOriginalRewardEvalAlgoConfig(MWOriginalRewardAlgoConfig):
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
class MWOriginalRewardConfig(HydraRunConfig):
    """
    MultiWalker 原版 Reward 运行配置类

    使用原版 reward 设计，移除 multiwalker_custom 中添加的额外奖励。
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = MWOriginalRewardTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = MWOriginalRewardEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════
    env_cfg: MWOriginalRewardEnvConfig = field(
        default_factory=MWOriginalRewardEnvConfig
    )
    eval_env_cfg: MWOriginalRewardEvalEnvConfig = field(
        default_factory=MWOriginalRewardEvalEnvConfig
    )

    train_algo_cfg: MWOriginalRewardTrainAlgoConfig = field(
        default_factory=MWOriginalRewardTrainAlgoConfig
    )
    eval_algo_cfg: MWOriginalRewardEvalAlgoConfig = field(
        default_factory=MWOriginalRewardEvalAlgoConfig
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-original-reward",
            group="multiwalker",
            tags=["original-reward", "baseline"],
            sync_tensorboard=True,
        )
    )

    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            from_experiment=None,
            path=None,
        )
    )
