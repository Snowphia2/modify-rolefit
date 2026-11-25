"""
MAPDN baseline 默认配置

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
    MetricSpec,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig
from mmarl.framework.envs.mapdn.mmarl import MapdnEnvConfig
from mmarl.framework.envs.mapdn.mmarl.metrics import (
    VoltageDeviationParams,
    ReactivePowerParams,
    VoltageViolationParams,
)


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class MapdnBaselineEnvConfig(MapdnEnvConfig):
    """
    MAPDN baseline 环境配置

    使用 case33_3min_final 场景，配置默认的 MAPDN 环境参数。
    根据 scenario 自动设置 action_scale 和 action_bias。
    """

    def __init__(self, **kwargs: Any):
        # 如果未提供 scenario，设置默认值
        if "scenario" not in kwargs:
            kwargs["scenario"] = "case33_3min_final"  # 默认使用最常见的场景
        if "max_cycles" not in kwargs:
            kwargs["max_cycles"] = 240  # MAPDN 标准

        super().__init__(**kwargs)

    def __post_init__(self):
        """后处理：设置 action_scale 和 action_bias"""
        # 调用父类的 __post_init__（处理 data_path）
        super().__post_init__()

        # 根据 scenario 设置 action_scale 和 action_bias（如果未设置）
        # 参考 mapdn_types.py 的逻辑
        if self.action_scale is None or self.action_bias is None:
            if self.scenario == "case33_3min_final":
                self.action_bias = 0.0
                self.action_scale = 0.8
            elif self.scenario == "case141_3min_final":
                self.action_bias = 0.0
                self.action_scale = 0.6
            elif self.scenario == "case322_3min_final":
                self.action_bias = 0.0
                self.action_scale = 0.8

        # 注意：不在 __post_init__ 中设置 metric_cfgs，避免 OmegaConf 序列化问题
        # metric_cfgs 会在实际使用时通过 get_default_metric_specs() 获取

    def get_default_metric_specs(self) -> list[MetricSpec]:
        """
        获取默认的 Metric 配置列表

        返回常用的 MAPDN Metrics：电压偏差、无功功率、电压违规。

        注意：由于 OmegaConf 序列化限制，默认 metrics 不在初始化时设置。
        用户可以通过命令行或配置文件手动添加 metrics。

        :return: MetricSpec 列表
        """
        return [
            MetricSpec(
                name="voltage_deviation",
                impl_id="mapdn.voltage_deviation",
                params=VoltageDeviationParams(),
            ),
            MetricSpec(
                name="reactive_power",
                impl_id="mapdn.reactive_power",
                params=ReactivePowerParams(),
            ),
            MetricSpec(
                name="voltage_violation",
                impl_id="mapdn.voltage_violation",
                params=VoltageViolationParams(),
            ),
        ]


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnBaselineAlgoConfig(BaseMAPPOAlgoConfig):
    """
    MAPDN baseline 算法配置

    继承 BaseMAPPOAlgoConfig，使用标准 MAPPO 参数。
    """

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,  # 标准值
            share_param=True,
            fixed_order=True,
        )
    )


@dataclass
class MapdnBaselineTrainAlgoConfig(MapdnBaselineAlgoConfig):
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
class MapdnBaselineEvalAlgoConfig(MapdnBaselineAlgoConfig):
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
class MapdnBaselineConfig(HydraRunConfig):
    """
    MAPDN baseline 默认配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    可以直接嵌套使用 env_cfg 和 algo_cfg，符合 Hydra 最佳实践。

    命令行覆盖示例：
    - env_cfg.scenario=case141_3min_final
    - env_cfg.max_cycles=500
    - algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    # 环境配置（嵌套，使用 dataclass 版本）
    env_cfg: MapdnBaselineEnvConfig = field(default_factory=MapdnBaselineEnvConfig)

    # 算法配置（嵌套，直接存储 Train/Eval 实例）
    train_algo_cfg: MapdnBaselineTrainAlgoConfig = field(
        default_factory=lambda: MapdnBaselineTrainAlgoConfig(
            train=TrainConfig(num_env_steps=20000000)
        )
    )
    eval_algo_cfg: MapdnBaselineEvalAlgoConfig = field(
        default_factory=MapdnBaselineEvalAlgoConfig
    )

    # Wandb 配置（嵌套）
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-mapdn",
            group="baseline",
            tags=["mapdn", "baseline"],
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
