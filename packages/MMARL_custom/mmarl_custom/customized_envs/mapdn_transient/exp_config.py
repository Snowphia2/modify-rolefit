"""
MAPDN Transient 默认配置

提供统一的配置类，用于 Hydra 和转换为 ExperimentConfig。
包含 MAPDN 专用的暂态判定器和奖励整形器参数。
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar

from mmarl.framework.core.configs.algo_configs import (
    BaseMAPPOAlgoConfig,
    PPOParamConfig,
    MultiAlgoEvalConfig,
)
from mmarl.framework.core.configs.configs import (
    SeedConfig,
    DeviceConfig,
    TrainConfig,
    EvalConfig,
    WandbConfig,
    CheckpointConfig,
    ExperimentConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.envs.mapdn.mmarl import MapdnEnvConfig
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
from mmarl.framework.core import EnvId, AlgoId

# 导入 Playbook 参数
from .overrides import (
    LoadAddGridParams,
    DisturbanceWindow,
    MapdnCurriculumParams,
    MapdnStageParams,
    MapdnEventType,
)


# ════════════════════════════════════════════════════════════════
# 暂态框架配置（MAPDN 专用参数）
# ════════════════════════════════════════════════════════════════


def get_mapdn_detector_config() -> TransientDetectorConfig:
    """
    获取 MAPDN 专用的暂态判定器配置

    参数设计（参考 transient_migration_plan.md）：
    - window_size=10: 对应 50 秒（1 step = 5 秒）
    - delta_steady=0.005 pu/step: 电压变化率阈值
    - delta_collapse=0.05 pu/step: 电压快速跌落阈值
    - jerk_threshold=0.002 pu/step²: 加速度变化率阈值
    - safe_range=(0.95, 1.05) pu: 电压安全范围
    """
    return TransientDetectorConfig(
        window_size=10,
        delta_steady=0.005,  # pu/step
        delta_collapse=0.05,  # pu/step
        jerk_threshold=0.002,  # pu/step²
        safe_range=(0.95, 1.05),  # pu
    )


def get_mapdn_reward_config() -> PhaseAdaptiveRewardConfig:
    """
    获取 MAPDN 专用的奖励整形器配置

    参数设计：
    - 稳态期：主要依赖原有 Reward 维持电压
    - 暂态期：提升趋势项权重，鼓励回稳
    - 归一化因子针对 pu 单位调整
    """
    return PhaseAdaptiveRewardConfig(
        # 稳态期参数
        steady_velocity_weight=0.4,
        steady_variance_weight=0.4,
        # 暂态期参数
        transient_trend_weight=0.6,
        # 崩溃惩罚
        collapse_penalty=-100.0,
        # 归一化参数（针对 pu 单位）
        velocity_scale=0.01,  # pu/step
        variance_scale=0.001,  # pu²
        trend_scale=0.0001,
        # 总体缩放（叠加到原有 reward 上）
        global_scale=0.5,
    )


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnTransientEnvConfig(MapdnEnvConfig):
    """
    MAPDN 暂态环境配置

    继承 MapdnEnvConfig，添加暂态框架配置。
    """

    # ════════════════════════════════════════════════════════════════
    # MAPDN 必须参数（根据 scenario 设置）
    # ════════════════════════════════════════════════════════════════
    action_scale: float = 0.8  # case33_3min_final 默认值
    action_bias: float = 0.0

    # ════════════════════════════════════════════════════════════════
    # 暂态框架配置
    # ════════════════════════════════════════════════════════════════
    transient_detector_config: TransientDetectorConfig = field(
        default_factory=get_mapdn_detector_config
    )
    transient_reward_config: PhaseAdaptiveRewardConfig = field(
        default_factory=get_mapdn_reward_config
    )

    # 是否启用暂态奖励叠加
    transient_reward_enabled: bool = True

    # 是否扩展观测空间（添加导数和阶段信息）
    extended_obs_enabled: bool = True

    def __post_init__(self) -> None:
        """初始化后处理：设置课程学习 Playbook 和默认 Metrics"""
        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用默认 Metrics
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = self.get_default_metric_specs()

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：使用课程学习 Playbook
        #
        # 课程学习策略：
        # - 阶段 1（0-4M 步）：无扰动
        # - 阶段 2（4M-8M 步）：引入负载增加扰动（LoadAddEvent）
        #
        # 扰动控制逻辑：
        # - min_trigger_step=50: episode 中最早触发步数（episode 共 240 步）
        # - disturbance_duration=100: 扰动持续 100 步（确保在 episode 结束前恢复）
        # - trigger_prob=0.004: 每步触发概率（1000 步内约 1-2 次）
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="mapdn_curriculum",
                impl_id="custom.mapdn.curriculum",
                params=MapdnCurriculumParams(
                    stages=[
                        MapdnStageParams(
                            start_step=5_000_000,
                            end_step=10_000_000,
                            event_type=MapdnEventType.LOAD_ADD,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                        ),
                    ],
                    min_trigger_step=50,  # episode 中最早触发步数（episode 共 240 步）
                    disturbance_duration=100,  # 扰动持续 100 步（确保在 episode 结束前恢复）
                    add_value_min=0.0,
                    add_value_max=1,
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
class MapdnTransientEvalEnvConfig(MapdnTransientEnvConfig):
    """
    MAPDN Transient Eval 环境配置

    特性：
    - max_cycle = 240（MAPDN 标准配置）
    - 11 组参数网格测试
    - 单窗口扰动：50~150
    """

    def __post_init__(self) -> None:
        """初始化后处理：覆盖父类配置并设置 Eval Playbook 和 Metrics"""
        # 调用父类 __post_init__ 以确保 data_path 正确处理（添加结尾 /）
        super().__post_init__()

        # 设置 max_cycle
        self.max_cycle = 240

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用分组 Metric 区分不同负载组
        #
        # 分组策略（对应 11 组 LoadAdd 网格测试）：
        # - small: ranks [0, 1, 2, 3, 4] → 负载值 0.0~0.4
        # - large: ranks [5, 6, 7, 8, 9] → 负载值 0.5~0.9
        # - rank 10（负载 1.0）不归入分组，但计入 overall 统计
        # ════════════════════════════════════════════════════════════════
        default_metrics = self.get_default_metric_specs()

        # 定义分组配置
        rank_groups = [
            RankGroup(name="small", ranks=[0, 1, 2, 3, 4]),
            RankGroup(name="large", ranks=[5, 6, 7, 8, 9]),
        ]
        grouped_params = RankGroupedMetricParams(
            groups=rank_groups,
            include_overall=True,  # 同时输出总体统计
        )

        # 需要分组的 Metric 列表
        metrics_to_group = {
            "voltage_deviation",
            "episode_voltage_deviation",
            "episode_reward",
            "episode_voltage_out_of_control",
            "episode_controllable_ratio",
        }

        # 过滤掉需要分组的 metric
        filtered_metrics = [
            m for m in default_metrics if m.name not in metrics_to_group
        ]

        # 添加分组版本的 metric
        grouped_metrics = [
            MetricSpec(
                name="voltage_deviation",
                impl_id="mapdn.voltage_deviation",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="episode_voltage_deviation",
                impl_id="mapdn.episode_voltage_deviation",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="episode_reward",
                impl_id="mapdn.episode_reward",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="episode_voltage_out_of_control",
                impl_id="mapdn.episode_voltage_out_of_control",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="episode_controllable_ratio",
                impl_id="mapdn.episode_controllable_ratio",
                grouped_params=grouped_params,
            ),
        ]

        self.metric_cfgs = [*filtered_metrics, *grouped_metrics]

        # ════════════════════════════════════════════════════════════════
        # 设置 Eval Playbook：负载增加网格测试
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="load_add_grid",
                impl_id="custom.mapdn.load_add_grid",
                params=LoadAddGridParams(
                    num_groups=11,
                    add_value_min=0.0,
                    add_value_max=1,
                    windows=[DisturbanceWindow(trigger_step=50, restore_step=150)],
                ),
            ),
        ]


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnTransientAlgoConfig(BaseMAPPOAlgoConfig):
    """
    MAPDN Transient 算法配置

    继承 BaseMAPPOAlgoConfig，设置适合电压控制的超参数。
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
class MapdnTransientTrainAlgoConfig(MapdnTransientAlgoConfig):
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
class MapdnTransientEvalAlgoConfig(MapdnTransientAlgoConfig):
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
            n_eval_rollout_threads=11,  # 11 组参数网格
            eval_episodes=11,
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnTransientConfig(HydraRunConfig):
    """
    MAPDN Transient 默认配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = MapdnTransientTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = MapdnTransientEvalAlgoConfig
    _env_id: ClassVar = EnvId.MAPDN
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    # 环境配置
    env_cfg: MapdnTransientEnvConfig = field(default_factory=MapdnTransientEnvConfig)
    eval_env_cfg: MapdnTransientEvalEnvConfig = field(
        default_factory=MapdnTransientEvalEnvConfig
    )

    # 算法配置
    train_algo_cfg: MapdnTransientTrainAlgoConfig = field(
        default_factory=MapdnTransientTrainAlgoConfig
    )
    eval_algo_cfg: MapdnTransientEvalAlgoConfig = field(
        default_factory=MapdnTransientEvalAlgoConfig
    )

    # Wandb 配置
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-mapdn-transient",
            group="baseline",
            tags=["transient", "mapdn"],
            sync_tensorboard=True,
        )
    )

    # Checkpoint 配置
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            from_experiment=None,
            path=None,
        )
    )

    # ════════════════════════════════════════════════════════════════
    # 多算法 Eval 配置（支持命令行切换算法）
    # ════════════════════════════════════════════════════════════════
    multi_algo_eval: MultiAlgoEvalConfig = field(default_factory=MultiAlgoEvalConfig)

    def to_experiment(self) -> ExperimentConfig:
        """
        转换为 ExperimentConfig

        支持多算法评估：如果定义了 multi_algo_eval 且 algo_id 不为 None，
        则使用 multi_algo_eval 选择对应的算法配置。
        """
        from mmarl.framework.core.configs.configs import RunGroupConfig

        def _normalize_algo_id(algo_id: AlgoId | str | None) -> AlgoId | None:
            """将 algo_id 标准化为 AlgoId 枚举对象"""
            if algo_id is None:
                return None
            if isinstance(algo_id, AlgoId):
                return algo_id
            if isinstance(algo_id, str):
                # Hydra 命令行传递的是字符串，需要转换为枚举
                try:
                    return AlgoId[
                        algo_id
                    ]  # 通过枚举名称查找，如 "HAPPO" -> AlgoId.HAPPO
                except KeyError:
                    # 如果通过名称找不到，尝试通过值查找
                    for algo in AlgoId:
                        if algo.value == algo_id or algo.name == algo_id:
                            return algo
                    raise ValueError(f"Invalid algo_id: {algo_id}")
            return algo_id  # type: ignore[return-value]

        if self.mode == RunMode.TRAIN:
            env_cfg = self.env_cfg
            algo_cfg = self.train_algo_cfg
            effective_algo_id = getattr(algo_cfg, "algo_id", None) or self._algo_id
        else:
            env_cfg = self.eval_env_cfg
            # Eval 模式：优先使用 multi_algo_eval（如果定义了且 algo_id 不为 None）
            normalized_algo_id = _normalize_algo_id(self.algo_id)
            if self.multi_algo_eval is not None and normalized_algo_id is not None:
                algo_cfg = self.multi_algo_eval.get_by_algo(normalized_algo_id)
                effective_algo_id = normalized_algo_id
            else:
                algo_cfg = self.eval_algo_cfg
                effective_algo_id = normalized_algo_id or self._algo_id

        return ExperimentConfig(
            env_id=self._env_id,
            env_cfg=env_cfg,
            algo_id=effective_algo_id,
            algo_cfg=algo_cfg,
            wandb=self.wandb,
            run_group=getattr(self, "run_group", None) or RunGroupConfig(),
        )


# ════════════════════════════════════════════════════════════════
# MAPDN Transient 1M 版本配置
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnTransient1mEnvConfig(MapdnTransientEnvConfig):
    """
    MAPDN Transient 1M 环境配置

    课程学习策略：
    - 阶段 1（0-1M 步）：无扰动
    - 阶段 2（1M-1.5M 步）：小扰动 (add_value: 0.0~0.5 Mvar)
    - 阶段 3（1.5M-2M 步）：大扰动 (add_value: 0.5~1.0 Mvar)
    """

    def __post_init__(self) -> None:
        """初始化后处理：设置分阶段课程学习 Playbook"""
        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用默认 Metrics
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = self.get_default_metric_specs()

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：分阶段课程学习（1M-2M 步）
        #
        # 课程学习策略：
        # - 阶段 1（0-1M 步）：无扰动 - 稳态学习
        # - 阶段 2（1M-1.5M 步）：小扰动 (add_value: 0.0~0.5 Mvar)
        # - 阶段 3（1.5M-2M 步）：大扰动 (add_value: 0.5~1.0 Mvar)
        #
        # 扰动控制逻辑：
        # - min_trigger_step=50: episode 中最早触发步数（episode 共 240 步）
        # - disturbance_duration=100: 扰动持续 100 步（确保在 episode 结束前恢复）
        # - trigger_prob=0.004: 每步触发概率（1000 步内约 1-2 次）
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="mapdn_curriculum",
                impl_id="custom.mapdn.curriculum",
                params=MapdnCurriculumParams(
                    stages=[
                        # 阶段 2：1M-1.5M 步，小扰动 (0.0~0.5)
                        MapdnStageParams(
                            start_step=1_000_000,
                            end_step=1_500_000,
                            event_type=MapdnEventType.LOAD_ADD,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                            add_value_min=0.0,
                            add_value_max=0.5,
                        ),
                        # 阶段 3：1.5M-2M 步，大扰动 (0.5~1.0)
                        MapdnStageParams(
                            start_step=1_500_000,
                            end_step=2_000_000,
                            event_type=MapdnEventType.LOAD_ADD,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                            add_value_min=0.5,
                            add_value_max=1.0,
                        ),
                    ],
                    min_trigger_step=50,  # episode 中最早触发步数（episode 共 240 步）
                    disturbance_duration=100,  # 扰动持续 100 步（确保在 episode 结束前恢复）
                    add_value_min=0.0,  # 全局默认值（用于未指定 per-stage 的情况）
                    add_value_max=1.0,  # 全局默认值
                ),
            ),
        ]


@dataclass
class MapdnTransient1mConfig(HydraRunConfig):
    """
    MAPDN Transient 1M 配置类

    课程学习从 1M 步开始，分两阶段：1M-1.5M 小扰动，1.5M-2M 大扰动。
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = MapdnTransientTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = MapdnTransientEvalAlgoConfig
    _env_id: ClassVar = EnvId.MAPDN
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    # 环境配置
    env_cfg: MapdnTransient1mEnvConfig = field(
        default_factory=MapdnTransient1mEnvConfig
    )
    eval_env_cfg: MapdnTransientEvalEnvConfig = field(
        default_factory=MapdnTransientEvalEnvConfig
    )

    # 算法配置
    train_algo_cfg: MapdnTransientTrainAlgoConfig = field(
        default_factory=MapdnTransientTrainAlgoConfig
    )
    eval_algo_cfg: MapdnTransientEvalAlgoConfig = field(
        default_factory=MapdnTransientEvalAlgoConfig
    )

    # Wandb 配置
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-mapdn-transient-1m",
            group="baseline",
            tags=["transient", "mapdn", "1m"],
            sync_tensorboard=True,
        )
    )

    # Checkpoint 配置
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            from_experiment=None,
            path=None,
        )
    )

    # ════════════════════════════════════════════════════════════════
    # 多算法 Eval 配置（支持命令行切换算法）
    # ════════════════════════════════════════════════════════════════
    multi_algo_eval: MultiAlgoEvalConfig = field(default_factory=MultiAlgoEvalConfig)

    def to_experiment(self) -> ExperimentConfig:
        """
        转换为 ExperimentConfig

        支持多算法评估：如果定义了 multi_algo_eval 且 algo_id 不为 None，
        则使用 multi_algo_eval 选择对应的算法配置。
        """
        from mmarl.framework.core.configs.configs import RunGroupConfig

        def _normalize_algo_id(algo_id: AlgoId | str | None) -> AlgoId | None:
            """将 algo_id 标准化为 AlgoId 枚举对象"""
            if algo_id is None:
                return None
            if isinstance(algo_id, AlgoId):
                return algo_id
            if isinstance(algo_id, str):
                # Hydra 命令行传递的是字符串，需要转换为枚举
                try:
                    return AlgoId[
                        algo_id
                    ]  # 通过枚举名称查找，如 "HAPPO" -> AlgoId.HAPPO
                except KeyError:
                    # 如果通过名称找不到，尝试通过值查找
                    for algo in AlgoId:
                        if algo.value == algo_id or algo.name == algo_id:
                            return algo
                    raise ValueError(f"Invalid algo_id: {algo_id}")
            return algo_id  # type: ignore[return-value]

        if self.mode == RunMode.TRAIN:
            env_cfg = self.env_cfg
            algo_cfg = self.train_algo_cfg
            effective_algo_id = getattr(algo_cfg, "algo_id", None) or self._algo_id
        else:
            env_cfg = self.eval_env_cfg
            # Eval 模式：优先使用 multi_algo_eval（如果定义了且 algo_id 不为 None）
            normalized_algo_id = _normalize_algo_id(self.algo_id)
            if self.multi_algo_eval is not None and normalized_algo_id is not None:
                algo_cfg = self.multi_algo_eval.get_by_algo(normalized_algo_id)
                effective_algo_id = normalized_algo_id
            else:
                algo_cfg = self.eval_algo_cfg
                effective_algo_id = normalized_algo_id or self._algo_id

        return ExperimentConfig(
            env_id=self._env_id,
            env_cfg=env_cfg,
            algo_id=effective_algo_id,
            algo_cfg=algo_cfg,
            wandb=self.wandb,
            run_group=getattr(self, "run_group", None) or RunGroupConfig(),
        )
