"""
SUMO baseline 默认配置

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
    MetricSpec,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig
from mmarl.framework.core import EnvId, AlgoId
from mmarl.framework.envs.sumo.mmarl import SumoEnvConfig
from mmarl.framework.envs.sumo.mmarl.metrics import (
    WaitingTimeParams,
    QueueLengthParams,
    AverageSpeedParams,
)


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class SumoBaselineEnvConfig(SumoEnvConfig):
    """
    SUMO baseline 环境配置

    使用 grid4x4 场景，配置默认的 SUMO 环境参数。
    """

    def __init__(self, **kwargs: Any):
        # 如果未提供场景文件，设置默认值
        if "net_file" not in kwargs:
            kwargs["net_file"] = "packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml"
        if "route_file" not in kwargs:
            kwargs["route_file"] = "packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4_1.rou.xml"
        if "num_seconds" not in kwargs:
            kwargs["num_seconds"] = 3000  # SUMO 标准
        
        super().__init__(**kwargs)

    def get_default_metric_specs(self) -> list[MetricSpec]:
        """
        获取默认的 Metric 配置列表

        返回常用的 SUMO Metrics：等待时间、队列长度、平均速度。

        注意：由于 OmegaConf 序列化限制，默认 metrics 不在初始化时设置。
        用户可以通过命令行或配置文件手动添加 metrics。

        :return: MetricSpec 列表
        """
        return [
            MetricSpec(
                name="waiting_time",
                impl_id="sumo.waiting_time",
                params=WaitingTimeParams(),
            ),
            MetricSpec(
                name="queue_length",
                impl_id="sumo.queue_length",
                params=QueueLengthParams(),
            ),
            MetricSpec(
                name="average_speed",
                impl_id="sumo.average_speed",
                params=AverageSpeedParams(),
            ),
        ]


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoBaselineAlgoConfig(BaseMAPPOAlgoConfig):
    """
    SUMO baseline 算法配置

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
class SumoBaselineTrainAlgoConfig(SumoBaselineAlgoConfig):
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
class SumoBaselineEvalAlgoConfig(SumoBaselineAlgoConfig):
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
class SumoBaselineConfig(HydraRunConfig):
    """
    SUMO baseline 默认配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    可以直接嵌套使用 env_cfg 和 algo_cfg，符合 Hydra 最佳实践。

    命令行覆盖示例：
    - env_cfg.net_file="packages/SUMO/sumo_rl/nets/simple/simple.net.xml"
    - env_cfg.num_seconds=5000
    - algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = SumoBaselineTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = SumoBaselineEvalAlgoConfig
    _env_id: ClassVar = EnvId.SUMO
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    # 环境配置（嵌套，使用 dataclass 版本）
    env_cfg: SumoBaselineEnvConfig = field(default_factory=SumoBaselineEnvConfig)

    # 算法配置（嵌套，直接存储 Train/Eval 实例）
    train_algo_cfg: SumoBaselineTrainAlgoConfig = field(
        default_factory=SumoBaselineTrainAlgoConfig
    )
    eval_algo_cfg: SumoBaselineEvalAlgoConfig = field(
        default_factory=SumoBaselineEvalAlgoConfig
    )

    # Wandb 配置（嵌套）
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo",
            group="baseline",
            tags=["sumo", "baseline"],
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

