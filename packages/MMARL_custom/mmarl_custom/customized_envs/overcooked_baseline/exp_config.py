"""
Overcooked Baseline 默认配置

提供统一的配置类，用于 Hydra 和转换为 ExperimentConfig。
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
    ModelConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig
from mmarl.framework.envs.overcooked.mmarl.config import OvercookedEnvConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_configs import AlgoId


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class OvercookedBaselineEnvConfig(OvercookedEnvConfig):
    """
    Overcooked Baseline 环境配置

    使用默认配置，配置标准 Playbook 和 Metrics。
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        # 基础配置
        self.layout_name = "cramped_room"
        self.horizon = 400
        self.max_cycles = 400

        # 使用默认 Metrics（暂时为空，后续可以添加）
        self.metric_cfgs = self.get_default_metric_specs()


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class OvercookedBaselineAlgoConfig(BaseMAPPOAlgoConfig):
    """
    Overcooked Baseline 算法配置

    继承 BaseMAPPOAlgoConfig，使用优化后的超参数。
    """

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=True,
            fixed_order=True,
            actor_num_mini_batch=4,  # 增加 mini_batch（从 1）
            max_grad_norm=0.5,  # 收紧梯度裁剪（从 10.0）
            ppo_epoch=5,  # 减少 epoch（从 10）
        )
    )


@dataclass
class OvercookedBaselineTrainAlgoConfig(OvercookedBaselineAlgoConfig):
    """训练算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            n_rollout_threads=1,
            num_env_steps=2000000,  # 从 40M 降到 2M
            use_linear_lr_decay=True,  # 启用学习率衰减
        )
    )
    model: ModelConfig = field(  # type: ignore[assignment]
        default_factory=lambda: ModelConfig(
            lr=0.0005,  # 降低学习率（从 0.001）
            critic_lr=0.0002,  # 降低 critic 学习率（从 0.0005）
        )
    )


@dataclass
class OvercookedBaselineEvalAlgoConfig(OvercookedBaselineAlgoConfig):
    """评估算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            n_eval_rollout_threads=1,
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 配置类（使用嵌套结构）
# ════════════════════════════════════════════════════════════════


@dataclass
class OvercookedBaselineConfig(HydraRunConfig):
    """
    Overcooked Baseline 默认配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    可以直接嵌套使用 env_cfg、train_algo_cfg 和 eval_algo_cfg，符合 Hydra 最佳实践。

    命令行覆盖示例：
    - env_cfg.layout_name=asymmetric_advantages
    - env_cfg.horizon=500
    - train_algo_cfg.algo.gamma=0.99
    - eval_algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = OvercookedBaselineTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = OvercookedBaselineEvalAlgoConfig
    _env_id: ClassVar = EnvId.OVERCOOKED
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    # 环境配置（嵌套，使用 dataclass 版本）
    env_cfg: OvercookedBaselineEnvConfig = field(
        default_factory=OvercookedBaselineEnvConfig
    )

    # 算法配置（嵌套，直接存储 Train/Eval 实例）
    train_algo_cfg: OvercookedBaselineTrainAlgoConfig = field(
        default_factory=OvercookedBaselineTrainAlgoConfig
    )
    eval_algo_cfg: OvercookedBaselineEvalAlgoConfig = field(
        default_factory=OvercookedBaselineEvalAlgoConfig
    )

    # Wandb 配置（嵌套）
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-overcooked",
            group="baseline",
            tags=["overcooked", "baseline"],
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
