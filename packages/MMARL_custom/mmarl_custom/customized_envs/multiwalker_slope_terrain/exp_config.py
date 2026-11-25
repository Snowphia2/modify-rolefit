"""
MultiWalker 斜坡地形环境配置

核心特性：
- 训练：角度课程学习（0-20M 平地，20M-30M 分阶段递增角度）
- 评估：30 rank 斜坡网格（0.5°-15°）
- 无 Outage Observation：35 维（不含 outage one-hot）
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar

from mmarl.framework.core.configs.algo_configs import (
    BaseMAPPOAlgoConfig,
    PPOParamConfig,
)
from mmarl.framework.core.configs.configs import (
    SeedConfig,
    DeviceConfig,
    TrainConfig,
    EvalConfig,
    WandbConfig,
    CheckpointConfig,
    SweepConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig
from mmarl.framework.core.env.plugins.core.metrics import (
    MetricSpec,
    RankGroup,
    RankGroupedMetricParams,
)
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core import EnvId, AlgoId

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY（slope 专用）
# ════════════════════════════════════════════════════════════════
from .overrides.metrics import (
    SlopeTransientPhaseMetric,  # noqa: F401
)

# ════════════════════════════════════════════════════════════════
# 导入父类配置
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    ContinuousEnvConfig,
    ContinuousEvalEnvConfig,
)

# 导入 Playbook 参数
from .overrides.slope_curriculum_playbook import (
    SlopeCurriculumParams,
    SlopeStageParams,
)
from .overrides.slope_grid_playbook import (
    SlopeTerrainGridParams,
)


# ════════════════════════════════════════════════════════════════
# 环境配置：训练用（角度课程学习）
# ════════════════════════════════════════════════════════════════


@dataclass
class SlopeTerrainEnvConfig(ContinuousEnvConfig):
    """
    斜坡地形环境配置（训练）

    课程学习策略：
    - 阶段 0 (0-20M)：基础训练（平地，无斜坡）
    - 阶段 1 (20M-22M)：小角度（0°-5°）- 2M 步
    - 阶段 2 (22M-26M)：中角度（5°-10°）- 4M 步
    - 阶段 3 (26M-30M)：大角度（10°-15°）- 4M 步
    """

    reward_mode: str = "phase_reward"
    baseline_compatible_obs: bool = False
    terrain_roughness: float = 0.2

    # 阶段化奖励参数
    reward_steady_velocity_weight: float = 0.5
    reward_steady_variance_weight: float = 0.3
    reward_transient_penalty: float = 1.0
    reward_collapse_penalty: float = -50.0
    reward_velocity_scale: float = 2.0
    reward_variance_scale: float = 0.1
    reward_trend_scale: float = 1.0
    reward_global_scale: float = 1.0

    def __post_init__(self) -> None:
        """初始化后处理：设置基础配置"""
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1500
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：分阶段角度课程学习
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="slope_curriculum",
                impl_id="custom.slope_terrain.curriculum",
                params=SlopeCurriculumParams(
                    stages=[
                        # 阶段 1：20M-22M 步，小角度（0°-5°）
                        SlopeStageParams(
                            start_step=20_000_000,
                            end_step=22_000_000,
                            angle_min=0.0,
                            angle_max=5.0,
                        ),
                        # 阶段 2：22M-26M 步，中角度（5°-10°）
                        SlopeStageParams(
                            start_step=22_000_000,
                            end_step=26_000_000,
                            angle_min=5.0,
                            angle_max=10.0,
                        ),
                        # 阶段 3：26M-30M 步，大角度（10°-15°）
                        SlopeStageParams(
                            start_step=26_000_000,
                            end_step=30_000_000,
                            angle_min=10.0,
                            angle_max=15.0,
                        ),
                    ],
                    flat_before_length=50,
                    slope_length=100,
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
            # Phase Detector Metrics（用于调试各 detector 的判定结果）
            MetricSpec(
                name="phase_transient",
                impl_id="multiwalker.phase_transient",
                params=None,
            ),
            MetricSpec(
                name="phase_trend",
                impl_id="multiwalker.phase_trend",
                params=None,
            ),
            MetricSpec(
                name="phase_energy",
                impl_id="multiwalker.phase_energy",
                params=None,
            ),
            MetricSpec(
                name="phase_velocity",
                impl_id="multiwalker.phase_velocity",
                params=None,
            ),
            MetricSpec(
                name="phase_combined",
                impl_id="multiwalker.phase_combined",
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

        env_args["custom"]["reward_config"] = {
            "steady_velocity_weight": self.reward_steady_velocity_weight,
            "steady_variance_weight": self.reward_steady_variance_weight,
            "transient_penalty": self.reward_transient_penalty,
            "collapse_penalty": self.reward_collapse_penalty,
            "velocity_scale": self.reward_velocity_scale,
            "variance_scale": self.reward_variance_scale,
            "trend_scale": self.reward_trend_scale,
            "global_scale": self.reward_global_scale,
        }

        return env_args


# ════════════════════════════════════════════════════════════════
# 环境配置：评估用（30 rank 斜坡网格）
# ════════════════════════════════════════════════════════════════


@dataclass
class SlopeTerrainEvalEnvConfig(ContinuousEvalEnvConfig):
    """
    斜坡地形评估配置

    特性：
    - 30 个 rank 对应 30 个斜坡角度（0.5°-15°）
    - 地形模式：[平地 50 步 → 上坡 100 步 → 平地 400 步]
    """

    reward_mode: str = "phase_reward"
    baseline_compatible_obs: bool = False
    terrain_roughness: float = 0.2

    # 阶段化奖励参数
    reward_steady_velocity_weight: float = 0.5
    reward_steady_variance_weight: float = 0.3
    reward_transient_penalty: float = 1.0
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
        self.max_cycles = 1500
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # Eval Playbook 配置：30 rank 斜坡网格
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="slope_terrain_grid",
                impl_id="custom.slope_terrain.grid",
                params=SlopeTerrainGridParams(),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用分组 Metric 区分不同角度组
        # ════════════════════════════════════════════════════════════════
        default_metrics = self.get_default_metric_specs()

        # 定义分组配置（low, medium, high）
        rank_groups = [
            RankGroup(name="low", ranks=list(range(0, 10))),  # 0.5°-5°
            RankGroup(name="medium", ranks=list(range(10, 20))),  # 5.5°-10°
            RankGroup(name="high", ranks=list(range(20, 30))),  # 10.5°-15°
        ]
        grouped_params = RankGroupedMetricParams(
            groups=rank_groups,
            include_overall=True,
        )

        metrics_to_group = {"package_angle", "early_stop", "package_x", "delta_angle"}
        filtered_metrics = [
            m for m in default_metrics if m.name not in metrics_to_group
        ]

        grouped_metrics = [
            MetricSpec(
                name="package_angle",
                impl_id="multiwalker.package_angle",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="early_stop",
                impl_id="multiwalker.early_stop",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="package_x",
                impl_id="multiwalker.package_progress",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="delta_angle",
                impl_id="multiwalker.delta_angle",
                grouped_params=grouped_params,
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # TimeSeries Metrics
        # ════════════════════════════════════════════════════════════════
        time_series_metrics = [
            MetricSpec(
                name="package_angle_ts",
                impl_id="multiwalker.package_angle_ts",
                params=None,
            ),
            MetricSpec(
                name="package_angular_velocity_ts",
                impl_id="multiwalker.package_angular_velocity_ts",
                params=None,
            ),
            MetricSpec(
                name="package_angle_derivative_ts",
                impl_id="multiwalker.package_angle_derivative_ts",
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
            # Phase Detector Metrics（用于调试各 detector 的判定结果）
            MetricSpec(
                name="phase_transient",
                impl_id="multiwalker.phase_transient",
                params=None,
            ),
            MetricSpec(
                name="phase_trend",
                impl_id="multiwalker.phase_trend",
                params=None,
            ),
            MetricSpec(
                name="phase_energy",
                impl_id="multiwalker.phase_energy",
                params=None,
            ),
            MetricSpec(
                name="phase_velocity",
                impl_id="multiwalker.phase_velocity",
                params=None,
            ),
            MetricSpec(
                name="phase_combined",
                impl_id="multiwalker.phase_combined",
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
            "transient_penalty": self.reward_transient_penalty,
            "collapse_penalty": self.reward_collapse_penalty,
            "velocity_scale": self.reward_velocity_scale,
            "variance_scale": self.reward_variance_scale,
            "trend_scale": self.reward_trend_scale,
            "global_scale": self.reward_global_scale,
        }

        return env_args


# ════════════════════════════════════════════════════════════════
# 环境配置：Baseline 训练用（纯平地，无 playbook）
# ════════════════════════════════════════════════════════════════


@dataclass
class SlopeBaselineEnvConfig(ContinuousEnvConfig):
    """
    斜坡地形 Baseline 环境配置（训练）

    特性：
    - 纯平地训练，无 playbook，无斜坡
    - 20M 步基础训练
    """

    reward_mode: str = "phase_reward"
    baseline_compatible_obs: bool = False
    terrain_roughness: float = 0.2

    # 阶段化奖励参数
    reward_steady_velocity_weight: float = 0.5
    reward_steady_variance_weight: float = 0.3
    reward_transient_penalty: float = 1.0
    reward_collapse_penalty: float = -50.0
    reward_velocity_scale: float = 2.0
    reward_variance_scale: float = 0.1
    reward_trend_scale: float = 1.0
    reward_global_scale: float = 1.0

    def __post_init__(self) -> None:
        """初始化后处理：设置基础配置"""
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # 无 Playbook 配置（纯平地）
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = []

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
            # Phase Detector Metrics（用于调试各 detector 的判定结果）
            MetricSpec(
                name="phase_transient",
                impl_id="multiwalker.phase_transient",
                params=None,
            ),
            MetricSpec(
                name="phase_trend",
                impl_id="multiwalker.phase_trend",
                params=None,
            ),
            MetricSpec(
                name="phase_energy",
                impl_id="multiwalker.phase_energy",
                params=None,
            ),
            MetricSpec(
                name="phase_velocity",
                impl_id="multiwalker.phase_velocity",
                params=None,
            ),
            MetricSpec(
                name="phase_combined",
                impl_id="multiwalker.phase_combined",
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

        env_args["custom"]["reward_config"] = {
            "steady_velocity_weight": self.reward_steady_velocity_weight,
            "steady_variance_weight": self.reward_steady_variance_weight,
            "transient_penalty": self.reward_transient_penalty,
            "collapse_penalty": self.reward_collapse_penalty,
            "velocity_scale": self.reward_velocity_scale,
            "variance_scale": self.reward_variance_scale,
            "trend_scale": self.reward_trend_scale,
            "global_scale": self.reward_global_scale,
        }

        return env_args


# ════════════════════════════════════════════════════════════════
# 环境配置：Baseline 评估用（无 event）
# ════════════════════════════════════════════════════════════════


@dataclass
class SlopeBaselineEvalEnvConfig(ContinuousEvalEnvConfig):
    """
    斜坡地形 Baseline 评估配置

    特性：
    - 普通评估，无 event，无斜坡
    """

    reward_mode: str = "phase_reward"
    baseline_compatible_obs: bool = False
    terrain_roughness: float = 0.2

    # 阶段化奖励参数
    reward_steady_velocity_weight: float = 0.5
    reward_steady_variance_weight: float = 0.3
    reward_transient_penalty: float = 1.0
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
        self.max_cycles = 1000
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # 无 Playbook 配置（无 event）
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = []

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置（普通 Metrics，无分组）
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = [
            *self.get_default_metric_specs(),
            MetricSpec(
                name="transient_phase",
                impl_id="multiwalker.transient_phase",
                params=None,
            ),
            # Phase Detector Metrics（用于调试各 detector 的判定结果）
            MetricSpec(
                name="phase_transient",
                impl_id="multiwalker.phase_transient",
                params=None,
            ),
            MetricSpec(
                name="phase_trend",
                impl_id="multiwalker.phase_trend",
                params=None,
            ),
            MetricSpec(
                name="phase_energy",
                impl_id="multiwalker.phase_energy",
                params=None,
            ),
            MetricSpec(
                name="phase_velocity",
                impl_id="multiwalker.phase_velocity",
                params=None,
            ),
            MetricSpec(
                name="phase_combined",
                impl_id="multiwalker.phase_combined",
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

        env_args["custom"]["reward_config"] = {
            "steady_velocity_weight": self.reward_steady_velocity_weight,
            "steady_variance_weight": self.reward_steady_variance_weight,
            "transient_penalty": self.reward_transient_penalty,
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
class SlopeTerrainAlgoConfig(BaseMAPPOAlgoConfig):
    """算法配置基类"""

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=True,
            fixed_order=True,
        )
    )


@dataclass
class SlopeTerrainTrainAlgoConfig(SlopeTerrainAlgoConfig):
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
class SlopeTerrainEvalAlgoConfig(SlopeTerrainAlgoConfig):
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
# Hydra 配置类（角度课程学习）
# ════════════════════════════════════════════════════════════════


@dataclass
class SlopeTerrainRunConfig(HydraRunConfig):
    """斜坡地形环境运行配置类（角度课程学习）"""

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = SlopeTerrainTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = SlopeTerrainEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════
    env_cfg: SlopeTerrainEnvConfig = field(default_factory=SlopeTerrainEnvConfig)
    eval_env_cfg: SlopeTerrainEvalEnvConfig = field(
        default_factory=SlopeTerrainEvalEnvConfig
    )

    train_algo_cfg: SlopeTerrainTrainAlgoConfig = field(
        default_factory=SlopeTerrainTrainAlgoConfig
    )
    eval_algo_cfg: SlopeTerrainEvalAlgoConfig = field(
        default_factory=SlopeTerrainEvalAlgoConfig
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-slope-terrain",
            group="multiwalker",
            tags=["slope_terrain", "curriculum"],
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
# Hydra 配置类（Baseline）
# ════════════════════════════════════════════════════════════════


@dataclass
class SlopeBaselineRunConfig(HydraRunConfig):
    """斜坡地形 Baseline 运行配置类（纯平地）"""

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = SlopeTerrainTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = SlopeTerrainEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════
    env_cfg: SlopeBaselineEnvConfig = field(default_factory=SlopeBaselineEnvConfig)
    eval_env_cfg: SlopeBaselineEvalEnvConfig = field(
        default_factory=SlopeBaselineEvalEnvConfig
    )

    train_algo_cfg: SlopeTerrainTrainAlgoConfig = field(
        default_factory=SlopeTerrainTrainAlgoConfig
    )
    eval_algo_cfg: SlopeTerrainEvalAlgoConfig = field(
        default_factory=SlopeTerrainEvalAlgoConfig
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-slope-terrain",
            group="multiwalker",
            tags=["slope_terrain", "baseline"],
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
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    # 环境配置
    "SlopeTerrainEnvConfig",
    "SlopeTerrainEvalEnvConfig",
    "SlopeBaselineEnvConfig",
    "SlopeBaselineEvalEnvConfig",
    # 算法配置
    "SlopeTerrainAlgoConfig",
    "SlopeTerrainTrainAlgoConfig",
    "SlopeTerrainEvalAlgoConfig",
    # Hydra 配置
    "SlopeTerrainRunConfig",
    "SlopeBaselineRunConfig",
]
