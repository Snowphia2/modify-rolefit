"""
MultiWalker 无 Outage 连续暂态环境配置

支持三种奖励模式消融实验：
- pettingzoo_original: 原始 reward
- stab_only_two_level: 角度奖励版本
- phase_reward: 阶段化动态奖励

配置参数：
- reward_mode: 奖励模式
- baseline_compatible_obs: 是否使用原始观测维度
- terrain_roughness: 地形起伏倍数（默认 0.2）

课程学习策略：
- 阶段 1 (0-20M)：无扰动
- 阶段 2 (20M-25M)：Small Weight 扰动 (0.1~1.0)
- 阶段 3 (25M-30M)：Large Weight 扰动 (1.0~3.0)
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
    SweepConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core.env.plugins.core.metrics import (
    MetricSpec,
    RankGroup,
    RankGroupedMetricParams,
)
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core import EnvId, AlgoId

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)

# ════════════════════════════════════════════════════════════════
# 导入父类配置
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.exp_config import (
    TransientEnvConfig,
    TransientEvalEnvConfig,
)

# 导入 Playbook 参数
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_curriculum_playbook import (
    ContinuousCurriculumParams,
    ContinuousStageParams,
    ContinuousEventType,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_grid_playbook import (
    ContinuousGridParams,
    DisturbanceWindow,
)


# ════════════════════════════════════════════════════════════════
# 环境配置：训练用
# ════════════════════════════════════════════════════════════════


@dataclass
class NoOutageContinuousEnvConfig(TransientEnvConfig):
    """
    无 Outage 连续暂态环境配置（训练）

    新增字段：
    - reward_mode: 奖励模式（str）
    - 复用 baseline_compatible_obs 控制观测维度
    - terrain_roughness: 地形起伏倍数（默认 0.2）

    课程学习策略：
    - 阶段 1 (0-20M)：无扰动
    - 阶段 2 (20M-25M)：Small Weight 扰动 (0.1~1.0)
    - 阶段 3 (25M-30M)：Large Weight 扰动 (1.0~3.0)
    """

    # ════════════════════════════════════════════════════════════════
    # 新增字段：奖励模式
    # ════════════════════════════════════════════════════════════════
    reward_mode: str = "phase_reward"  # Hydra 需要 str

    # ════════════════════════════════════════════════════════════════
    # 从父类继承的字段（显式声明以支持 Hydra 命令行覆盖）
    # ════════════════════════════════════════════════════════════════
    baseline_compatible_obs: bool = False
    transient_terrain_enabled: bool = False
    transient_terrain_angle_min: float = 2.0
    transient_terrain_angle_max: float = 10.0
    transient_terrain_length_multiplier: float = 1.3
    terrain_roughness: float = 0.2  # 默认 0.2

    # 阶段化奖励参数
    reward_steady_velocity_weight: float = 0.5
    reward_steady_variance_weight: float = 0.3
    reward_transient_trend_weight: float = 0.5
    reward_collapse_penalty: float = -50.0
    reward_velocity_scale: float = 2.0
    reward_variance_scale: float = 0.1
    reward_trend_scale: float = 1.0
    reward_global_scale: float = 1.0

    def __post_init__(self) -> None:
        """初始化后处理：设置基础配置"""
        # ════════════════════════════════════════════════════════════════
        # 基础配置
        # ════════════════════════════════════════════════════════════════
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：分阶段 Weight 课程学习（无 Outage）
        #
        # 扰动控制逻辑：
        # - min_trigger_step=200: step >= 200 才开始考虑触发
        # - disturbance_duration=300: 每次扰动持续 300 步后恢复
        # - trigger_prob=0.004: 1000 步内约触发 1-2 次
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="continuous_curriculum",
                impl_id="custom.continuous.curriculum",
                params=ContinuousCurriculumParams(
                    stages=[
                        # 阶段 2：20M-25M 步，Small Weight 扰动 (0.1~1.0)
                        ContinuousStageParams(
                            start_step=20_000_000,
                            end_step=25_000_000,
                            event_type=ContinuousEventType.WEIGHT_CHANGE,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                            weight_min=0.1,
                            weight_max=1.0,
                        ),
                        # 阶段 3：25M-30M 步，Large Weight 扰动 (1.0~3.0)
                        ContinuousStageParams(
                            start_step=25_000_000,
                            end_step=30_000_000,
                            event_type=ContinuousEventType.WEIGHT_CHANGE,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                            weight_min=1.0,
                            weight_max=3.0,
                        ),
                    ],
                    min_trigger_step=200,  # step >= 200 才触发
                    disturbance_duration=300,  # 持续 300 步
                    weight_min=0.1,  # 全局默认值
                    weight_max=3.0,  # 全局默认值
                    outage_reduction=0.8,  # 保留字段（兼容性，不使用）
                ),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = [
            *self.get_default_metric_specs(),
            MetricSpec(
                name="transient_phase",
                impl_id="multiwalker.transient_phase",
                params=None,
            ),
        ]

    def to_harl_env_args(self) -> dict[str, Any]:
        """转换为 HARL 期望的 env_args 结构"""
        env_args = super().to_harl_env_args()

        if "custom" not in env_args:
            env_args["custom"] = {}

        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs
        env_args["custom"]["terrain_roughness"] = self.terrain_roughness
        env_args["custom"]["reward_mode"] = self.reward_mode

        # 传递阶段化奖励参数
        env_args["custom"]["reward_config"] = {
            "steady_velocity_weight": self.reward_steady_velocity_weight,
            "steady_variance_weight": self.reward_steady_variance_weight,
            "transient_trend_weight": self.reward_transient_trend_weight,
            "collapse_penalty": self.reward_collapse_penalty,
            "velocity_scale": self.reward_velocity_scale,
            "variance_scale": self.reward_variance_scale,
            "trend_scale": self.reward_trend_scale,
            "global_scale": self.reward_global_scale,
        }

        return env_args


# ════════════════════════════════════════════════════════════════
# 环境配置：评估用
# ════════════════════════════════════════════════════════════════


@dataclass
class NoOutageContinuousEvalEnvConfig(TransientEvalEnvConfig):
    """
    无 Outage 连续暂态环境评估配置

    特性：
    - max_cycles = 2000（双窗口扰动需要更长 episode）
    - 30 组参数网格测试（0.1~3.0）
    - 双窗口扰动：200-700 和 1200-1700
    """

    # ════════════════════════════════════════════════════════════════
    # 新增字段
    # ════════════════════════════════════════════════════════════════
    reward_mode: str = "phase_reward"

    # ════════════════════════════════════════════════════════════════
    # 从父类继承的字段
    # ════════════════════════════════════════════════════════════════
    baseline_compatible_obs: bool = False
    transient_terrain_enabled: bool = False
    transient_terrain_angle_min: float = 2.0
    transient_terrain_angle_max: float = 10.0
    transient_terrain_length_multiplier: float = 1.3
    terrain_roughness: float = 0.2  # 默认 0.2

    # 阶段化奖励参数
    reward_steady_velocity_weight: float = 0.5
    reward_steady_variance_weight: float = 0.3
    reward_transient_trend_weight: float = 0.5
    reward_collapse_penalty: float = -50.0
    reward_velocity_scale: float = 2.0
    reward_variance_scale: float = 0.1
    reward_trend_scale: float = 1.0
    reward_global_scale: float = 1.0

    def __post_init__(self) -> None:
        """初始化后处理"""
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000  # 2000 步（双窗口扰动）
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # Eval Playbook 配置：30 组参数网格 + 双窗口扰动（无 Outage）
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="continuous_grid",
                impl_id="custom.continuous.grid",
                params=ContinuousGridParams(
                    num_weight_groups=30,  # 30 组 Weight
                    weight_min=0.1,
                    weight_max=3.0,
                    outage_walker_indices=[],  # 空列表 = 无 Outage 组
                    outage_reduction=0.8,  # 保留字段（兼容性，不使用）
                    windows=[
                        DisturbanceWindow(trigger_step=200, restore_step=700),
                        DisturbanceWindow(trigger_step=1200, restore_step=1700),
                    ],
                ),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用分组 Metric 区分不同 Weight 组
        # ════════════════════════════════════════════════════════════════
        default_metrics = self.get_default_metric_specs()

        # 定义分组配置（small, large）
        # 30 组等步长：Weight[i] = 0.1 + i * (2.9/29)
        # Weight = 1.0 时 i ≈ 9，所以：
        # - small (0.1~1.0): ranks 0-9 (10 个)
        # - large (1.0~3.0): ranks 10-29 (20 个)
        rank_groups = [
            RankGroup(name="small", ranks=list(range(0, 10))),  # Weight 0.1~1.0
            RankGroup(name="large", ranks=list(range(10, 30))),  # Weight 1.0~3.0
        ]
        grouped_params_template = RankGroupedMetricParams(
            groups=rank_groups,
            include_overall=True,  # 同时输出总体统计
        )

        # 过滤掉需要分组的 metric，替换为分组版本
        metrics_to_group = {"package_angle", "early_stop", "package_x", "delta_angle"}
        filtered_metrics = [
            m for m in default_metrics if m.name not in metrics_to_group
        ]

        # 添加分组版本的 metric
        grouped_metrics = [
            # package_angle 分组版本
            MetricSpec(
                name="package_angle",
                impl_id="multiwalker.package_angle",
                grouped_params=grouped_params_template,
            ),
            # early_stop 分组版本
            MetricSpec(
                name="early_stop",
                impl_id="multiwalker.early_stop",
                grouped_params=grouped_params_template,
            ),
            # package_x 分组版本
            MetricSpec(
                name="package_x",
                impl_id="multiwalker.package_progress",
                grouped_params=grouped_params_template,
            ),
            # delta_angle 分组版本
            MetricSpec(
                name="delta_angle",
                impl_id="multiwalker.delta_angle",
                grouped_params=grouped_params_template,
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # TimeSeries Metrics：用于时序分析和稳态判定
        # ════════════════════════════════════════════════════════════════
        time_series_metrics = [
            # 角速度时序（主要稳态指标）
            MetricSpec(
                name="package_angular_velocity_ts",
                impl_id="multiwalker.package_angular_velocity_ts",
                params=None,
            ),
            # y 坐标时序（垂直位置）
            MetricSpec(
                name="package_y_ts",
                impl_id="multiwalker.package_y_ts",
                params=None,
            ),
            # y 方向速度时序（垂直速度）
            MetricSpec(
                name="package_y_velocity_ts",
                impl_id="multiwalker.package_y_velocity_ts",
                params=None,
            ),
            # Phase 时序（用于时序图着色）
            MetricSpec(
                name="phase_ts",
                impl_id="multiwalker.phase_ts",
                params=None,
            ),
        ]

        self.metric_cfgs = [
            *filtered_metrics,
            *grouped_metrics,
            MetricSpec(
                name="transient_phase",
                impl_id="multiwalker.transient_phase",
                params=None,
            ),
            *time_series_metrics,
        ]

    def to_harl_env_args(self) -> dict[str, Any]:
        """转换为 HARL 期望的 env_args 结构"""
        env_args = super().to_harl_env_args()

        if "custom" not in env_args:
            env_args["custom"] = {}

        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs
        env_args["custom"]["terrain_roughness"] = self.terrain_roughness
        env_args["custom"]["reward_mode"] = self.reward_mode

        env_args["custom"]["reward_config"] = {
            "steady_velocity_weight": self.reward_steady_velocity_weight,
            "steady_variance_weight": self.reward_steady_variance_weight,
            "transient_trend_weight": self.reward_transient_trend_weight,
            "collapse_penalty": self.reward_collapse_penalty,
            "velocity_scale": self.reward_velocity_scale,
            "variance_scale": self.reward_variance_scale,
            "trend_scale": self.reward_trend_scale,
            "global_scale": self.reward_global_scale,
        }

        return env_args


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class NoOutageContinuousAlgoConfig(BaseMAPPOAlgoConfig):
    """算法配置基类"""

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=True,
            fixed_order=True,
        )
    )


@dataclass
class NoOutageContinuousTrainAlgoConfig(NoOutageContinuousAlgoConfig):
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
class NoOutageContinuousEvalAlgoConfig(NoOutageContinuousAlgoConfig):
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
            n_eval_rollout_threads=30,  # 30 组参数
            eval_episodes=30,
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class NoOutageContinuousRunConfig(HydraRunConfig):
    """无 Outage 连续暂态环境运行配置类"""

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = NoOutageContinuousTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = NoOutageContinuousEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════
    env_cfg: NoOutageContinuousEnvConfig = field(
        default_factory=NoOutageContinuousEnvConfig
    )
    eval_env_cfg: NoOutageContinuousEvalEnvConfig = field(
        default_factory=NoOutageContinuousEvalEnvConfig
    )

    train_algo_cfg: NoOutageContinuousTrainAlgoConfig = field(
        default_factory=NoOutageContinuousTrainAlgoConfig
    )
    eval_algo_cfg: NoOutageContinuousEvalAlgoConfig = field(
        default_factory=NoOutageContinuousEvalAlgoConfig
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-transient-continuous-no-outage",
            group="multiwalker",
            tags=["transient", "continuous", "no_outage"],
            sync_tensorboard=True,
        )
    )

    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            from_experiment=None,
            path=None,
        )
    )

    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="sweep.yaml",
            n_agents=4,
            agent_delay=1,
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
            effective_algo_id = getattr(algo_cfg, "algo_id")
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
            wandb=getattr(self, "wandb", None),
            run_group=getattr(self, "run_group", None) or RunGroupConfig(),
        )


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "NoOutageContinuousEnvConfig",
    "NoOutageContinuousEvalEnvConfig",
    "NoOutageContinuousAlgoConfig",
    "NoOutageContinuousTrainAlgoConfig",
    "NoOutageContinuousEvalAlgoConfig",
    "NoOutageContinuousRunConfig",
]
