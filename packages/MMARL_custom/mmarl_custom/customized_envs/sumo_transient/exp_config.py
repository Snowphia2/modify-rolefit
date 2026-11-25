"""
SUMO Transient 默认配置

提供统一的配置类，用于 Hydra 和转换为 ExperimentConfig。
包含 SUMO 专用的暂态判定器和奖励整形器参数。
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
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core import EnvId, AlgoId
from mmarl.framework.envs.sumo.mmarl import SumoEnvConfig
from mmarl.framework.core.env.components.transient import (
    TransientDetectorConfig,
    PhaseAdaptiveRewardConfig,
)
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core.env.plugins.core.metrics import (
    MetricSpec,
    RankGroup,
    RankGroupedMetricParams,
)

# 导入 Playbook 参数
from .overrides import (
    SumoCurriculumParams,
    SumoStageParams,
    SumoEventType,
    SumoGridParams,
    DisturbanceWindow,
)


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mmarl.framework.core.configs.configs import ExperimentConfig
# ════════════════════════════════════════════════════════════════
# 暂态框架配置（SUMO 专用参数）
# ════════════════════════════════════════════════════════════════


def get_sumo_detector_config() -> TransientDetectorConfig:
    """
    获取 SUMO 专用的暂态判定器配置

    参数设计（参考计划文档）：
    - window_size=10: 对应 5 分钟历史（1 step = 30 秒）
    - delta_steady=5.0 s/step: 等待时间变化率阈值（稳态）
    - delta_collapse=30.0 s/step: 等待时间快速上升阈值（崩溃）
    - jerk_threshold=2.0 s/step²: 加速度变化率阈值
    - safe_range=(0, 300) s: 等待时间安全范围（0-300 秒）
    """
    return TransientDetectorConfig(
        window_size=10,  # 对应 5 分钟历史（30s * 10 = 300s）
        delta_steady=5.0,  # s/step（等待时间变化率阈值）
        delta_collapse=30.0,  # s/step（等待时间快速上升阈值）
        jerk_threshold=2.0,  # s/step²（加速度变化率阈值）
        safe_range=(0.0, 300.0),  # s（等待时间安全范围）
    )


def get_sumo_reward_config() -> PhaseAdaptiveRewardConfig:
    """
    获取 SUMO 专用的奖励整形器配置

    参数设计：
    - 稳态期：重点惩罚等待时间的方差，追求平稳
    - 暂态期：重点奖励等待时间下降趋势（队列消散）
    - 归一化因子针对秒级单位调整（等待时间范围 0-300s）
    """
    return PhaseAdaptiveRewardConfig(
        # 稳态期参数
        steady_velocity_weight=0.4,  # 惩罚等待时间变化速度
        steady_variance_weight=0.4,  # 惩罚等待时间方差
        # 暂态期参数
        transient_trend_weight=0.6,  # 重点奖励下降趋势
        # 崩溃惩罚
        collapse_penalty=-100.0,
        # 归一化参数（针对秒级单位，等待时间范围 0-300s）
        velocity_scale=10.0,  # s/step（等待时间变化率归一化）
        variance_scale=100.0,  # s²（等待时间方差归一化）
        trend_scale=10.0,  # s²/step（趋势项归一化）
        # 总体缩放（叠加到原有 reward 上）
        global_scale=0.5,
    )


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoTransientEnvConfig(SumoEnvConfig):
    """
    SUMO 暂态环境配置

    继承 SumoEnvConfig，添加暂态框架配置。
    强制设置 reward_fn="pressure" 和 delta_time=30。
    """

    # ════════════════════════════════════════════════════════════════
    # SUMO 必须参数（根据计划强制设置）
    # ════════════════════════════════════════════════════════════════
    reward_fn: str = "pressure"  # 强制使用 pressure 奖励
    delta_time: int = 30  # 强制设置 30 秒时间粒度

    # ════════════════════════════════════════════════════════════════
    # 暂态框架配置
    # ════════════════════════════════════════════════════════════════
    transient_detector_config: TransientDetectorConfig = field(
        default_factory=get_sumo_detector_config
    )
    transient_reward_config: PhaseAdaptiveRewardConfig = field(
        default_factory=get_sumo_reward_config
    )

    # 是否启用暂态奖励叠加
    transient_reward_enabled: bool = True

    # 是否扩展观测空间（添加等待时间、导数和阶段信息）
    extended_obs_enabled: bool = True

    def __post_init__(self) -> None:
        """初始化后处理：设置课程学习 Playbook 和默认 Metrics"""
        # 调用父类 __post_init__ 以计算 max_cycles
        super().__post_init__()

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用默认 Metrics
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = self.get_default_metric_specs()

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：使用课程学习 Playbook
        #
        # 课程学习策略：
        # - 阶段 1（0-5M 步）：无扰动
        # - 阶段 2（5M-10M 步）：引入车道关闭扰动（LaneCloseEvent）
        # - 阶段 3（10M-15M 步）：引入流量激增扰动（TrafficSurgeEvent）
        #
        # 扰动控制逻辑：
        # - min_trigger_step=30: episode 中最早触发步数（episode 通常 100-200 步）
        # - disturbance_duration=60: 扰动持续 60 步（确保在 episode 结束前恢复）
        # - trigger_prob=0.004: 每步触发概率（1000 步内约 1-2 次）
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="sumo_curriculum",
                impl_id="custom.sumo.curriculum",
                params=SumoCurriculumParams(
                    stages=[
                        SumoStageParams(
                            start_step=5_000_000,
                            end_step=10_000_000,
                            event_type=SumoEventType.LANE_CLOSE,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                        ),
                        SumoStageParams(
                            start_step=10_000_000,
                            end_step=15_000_000,
                            event_type=SumoEventType.TRAFFIC_SURGE,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                        ),
                    ],
                    min_trigger_step=30,  # episode 中最早触发步数
                    disturbance_duration=60,  # 扰动持续 60 步
                    surge_num_vehicles_min=20,
                    surge_num_vehicles_max=100,
                    lane_id="A2B2_1",
                ),
            ),
        ]

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        添加暂态框架配置到 env_args。
        """
        env_args = super().to_harl_env_args()

        # 添加暂态框架配置（由 Override 的 Interface 读取）
        env_args["_mmarl_transient"] = {
            "detector_config": self.transient_detector_config,
            "reward_config": self.transient_reward_config,
            "reward_enabled": self.transient_reward_enabled,
            "extended_obs_enabled": self.extended_obs_enabled,
        }

        return env_args


# ════════════════════════════════════════════════════════════════
# 环境配置：评估用
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoTransientEvalEnvConfig(SumoTransientEnvConfig):
    """
    SUMO Transient Eval 环境配置

    特性：
    - max_cycles = 2000（双窗口扰动需要更长 episode，对应约 1000 分钟）
    - 8 组参数网格测试（5 个流量激增 + 3 个车道关闭）
    - 双窗口扰动：200-700 和 1200-1700
    """

    def __post_init__(self) -> None:
        """初始化后处理：覆盖父类配置并设置 Eval Playbook 和 Metrics"""
        # 设置 num_seconds（必须在调用 super().__post_init__() 之前设置）
        # 这样父类才能正确计算 max_cycles
        # max_cycles = (num_seconds // delta_time) - 1
        # 对于 2000 步（双窗口扰动需要更长 episode）：
        # num_seconds = (2000 + 1) * 30 = 60030 秒 ≈ 1000 分钟
        self.num_seconds = 60030  # 对应 max_cycles = 2000

        # 调用父类 __post_init__ 以确保基础配置正确（计算 max_cycles）
        super().__post_init__()

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用分组 Metrics
        # ════════════════════════════════════════════════════════════════
        # 定义分组配置（small, large, outage）
        rank_groups = [
            RankGroup(name="small", ranks=[0, 1]),
            RankGroup(name="large", ranks=[2, 3, 4]),
            RankGroup(name="outage", ranks=[5, 6, 7, 8]),
        ]
        grouped_params = RankGroupedMetricParams(
            groups=rank_groups,
            include_overall=True,  # 同时输出总体统计
        )

        # 为所有 metric 配置分组版本
        self.metric_cfgs = [
            MetricSpec(
                name="waiting_time",
                impl_id="sumo.waiting_time",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="queue_length",
                impl_id="sumo.queue_length",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="average_speed",
                impl_id="sumo.average_speed",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="system_total_waiting_time",
                impl_id="sumo.system_total_waiting_time",
                grouped_params=grouped_params,
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # 设置 Eval Playbook：参数网格测试
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="sumo_grid",
                impl_id="custom.sumo.grid",
                params=SumoGridParams(
                    num_surge_groups=5,
                    surge_min=20,
                    surge_max=100,
                    lane_ids=["A2B2_1"],
                    windows=[
                        # 两个长窗口（1200 步），给系统时间完整走过稳态→暂态→崩溃。
                        DisturbanceWindow(trigger_step=150, restore_step=1350),
                        DisturbanceWindow(trigger_step=1450, restore_step=1999),
                    ],
                ),
            ),
        ]


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoTransientAlgoConfig(BaseMAPPOAlgoConfig):
    """
    SUMO Transient 算法配置

    继承 BaseMAPPOAlgoConfig，设置适合交通信号控制的超参数。
    """

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=True,
            fixed_order=True,
            ppo_epoch=5,
            actor_num_mini_batch=2,
        )
    )


@dataclass
class SumoTransientTrainAlgoConfig(SumoTransientAlgoConfig):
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
class SumoTransientEvalAlgoConfig(SumoTransientAlgoConfig):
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
            use_eval=True,
            n_eval_rollout_threads=8,  # 8 组参数网格
            eval_episodes=8,
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoTransientConfig(HydraRunConfig):
    """
    SUMO Transient 默认配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = SumoTransientTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = SumoTransientEvalAlgoConfig
    _env_id: ClassVar = EnvId.SUMO
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值（嵌套结构）
    # ════════════════════════════════════════════════════════════════
    env_cfg: SumoTransientEnvConfig = field(default_factory=SumoTransientEnvConfig)
    eval_env_cfg: SumoTransientEvalEnvConfig = field(
        default_factory=SumoTransientEvalEnvConfig
    )
    train_algo_cfg: SumoTransientTrainAlgoConfig = field(
        default_factory=SumoTransientTrainAlgoConfig
    )
    eval_algo_cfg: SumoTransientEvalAlgoConfig = field(
        default_factory=SumoTransientEvalAlgoConfig
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-transient",
            group="baseline",
            tags=["transient", "sumo"],
            sync_tensorboard=True,
        )
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            from_experiment=None,
            path=None,
        )
    )

    def to_experiment(self) -> "ExperimentConfig":
        """转换为 ExperimentConfig"""
        from mmarl.framework.core.configs.configs import ExperimentConfig

        if self.mode == RunMode.TRAIN:
            env_cfg = self.env_cfg
            algo_cfg = self.train_algo_cfg
        else:
            env_cfg = self.eval_env_cfg  # 使用 Eval 配置
            algo_cfg = self.eval_algo_cfg

        return ExperimentConfig(
            env_id=self._env_id,
            env_cfg=env_cfg,
            algo_id=self._algo_id,
            algo_cfg=algo_cfg,
            wandb=self.wandb,
        )
