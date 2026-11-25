"""
MultiWalker 暂态奖励环境配置

复用 multiwalker_transient 的配置结构，
可选添加阶段化奖励相关的配置参数。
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
    ExperimentConfig,
    SweepConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core import EnvId, AlgoId

# ════════════════════════════════════════════════════════════════
# 【关键】导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)

# ════════════════════════════════════════════════════════════════
# 导入 multiwalker_transient 的配置类和课程学习组件
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.exp_config import (
    TransientEnvConfig,
    TransientEvalEnvConfig,
)
from mmarl_custom.customized_envs.multiwalker_transient.overrides.curriculum_playbook import (
    CurriculumPlaybookParams,
    CurriculumStageParams,
    EventType,
)
from mmarl_custom.customized_envs.multiwalker_transient.overrides.transient_grid_playbook import (
    TransientGridParams,
)


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


@dataclass
class TransientRewardEnvConfig(TransientEnvConfig):
    """
    MultiWalker 暂态奖励环境配置（训练）

    继承自 TransientEnvConfig，支持：
    - baseline_compatible_obs: Baseline 兼容模式（显式声明以支持 Hydra 覆盖）
    - transient_terrain_enabled: 暂态地形配置（显式声明以支持 Hydra 覆盖）
    - 课程学习策略：
      - 阶段 1 (0-20M)：无扰动
      - 阶段 2 (20M-30M)：PackageWeightChange
      - 阶段 3 (30M-40M)：WalkerOutage
    """

    # ════════════════════════════════════════════════════════════════
    # 从父类继承的字段（显式声明以支持 Hydra 命令行覆盖）
    # ════════════════════════════════════════════════════════════════
    baseline_compatible_obs: bool = False  # Baseline 兼容模式
    transient_terrain_enabled: bool = False  # 暂态地形开关
    transient_terrain_angle_min: float = 2.0  # 最小坡度（度）
    transient_terrain_angle_max: float = 10.0  # 最大坡度（度）
    transient_terrain_length_multiplier: float = (
        1.3  # 最小段长度倍数（相对于 package_length）
    )

    # ════════════════════════════════════════════════════════════════
    # 地形起伏参数：控制地形随机起伏的倍数
    # ════════════════════════════════════════════════════════════════
    terrain_roughness: float = 1.0  # 地形起伏倍数（默认 2 倍）

    # ════════════════════════════════════════════════════════════════
    # 阶段化奖励参数（可配置超参数）
    # ════════════════════════════════════════════════════════════════
    # 稳态期
    reward_steady_velocity_weight: float = 0.5  # 角速度均值惩罚权重
    reward_steady_variance_weight: float = 0.3  # 角度方差惩罚权重
    # 暂态期
    reward_transient_trend_weight: float = 0.5  # 回稳趋势权重
    # 崩溃期
    reward_collapse_penalty: float = -50.0  # 崩溃惩罚值
    # 归一化
    reward_velocity_scale: float = 2.0  # 角速度归一化因子
    reward_variance_scale: float = 0.1  # 角度方差归一化因子
    reward_trend_scale: float = 1.0  # 回稳趋势归一化因子
    # 全局缩放
    reward_global_scale: float = 1.0  # 全局缩放因子

    def __post_init__(self):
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
        # Playbook 配置：使用课程学习 Playbook
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="curriculum_learning",
                impl_id="custom.transient.curriculum",
                params=CurriculumPlaybookParams(
                    stages=[
                        # 阶段 1：0-20M 步，无扰动（不配置任何 stage）
                        # 阶段 2：20M-30M 步，PackageWeightChange
                        CurriculumStageParams(
                            start_step=20_000_000,
                            end_step=30_000_000,
                            event_type=EventType.WEIGHT_CHANGE,
                            trigger_prob=0.05,
                        ),
                        # 阶段 3：30M-40M 步，WalkerOutage
                        CurriculumStageParams(
                            start_step=30_000_000,
                            end_step=40_000_000,
                            event_type=EventType.OUTAGE,
                            trigger_prob=0.05,
                        ),
                    ],
                ),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用默认 metrics + 暂态判定 Metric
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
        """
        转换为 HARL 期望的 env_args 结构

        覆写父类方法，将 baseline_compatible_obs 和奖励参数放入 custom 字典。
        """
        env_args = super().to_harl_env_args()

        if "custom" not in env_args:
            env_args["custom"] = {}
        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs
        env_args["custom"]["terrain_roughness"] = self.terrain_roughness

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


@dataclass
class TransientRewardEvalEnvConfig(TransientEvalEnvConfig):
    """
    MultiWalker 暂态奖励环境评估配置

    继承自 TransientEvalEnvConfig，支持：
    - baseline_compatible_obs: Baseline 兼容模式（显式声明以支持 Hydra 覆盖）
    - transient_terrain_enabled: 暂态地形配置（显式声明以支持 Hydra 覆盖）
    - 参数网格测试配置

    使用参数网格测试不同扰动参数组合下的性能。
    """

    # ════════════════════════════════════════════════════════════════
    # 从父类继承的字段（显式声明以支持 Hydra 命令行覆盖）
    # ════════════════════════════════════════════════════════════════
    baseline_compatible_obs: bool = False  # Baseline 兼容模式
    transient_terrain_enabled: bool = False  # 暂态地形开关
    transient_terrain_angle_min: float = 2.0  # 最小坡度（度）
    transient_terrain_angle_max: float = 10.0  # 最大坡度（度）
    transient_terrain_length_multiplier: float = (
        1.3  # 最小段长度倍数（相对于 package_length）
    )

    # ════════════════════════════════════════════════════════════════
    # 地形起伏参数（与 TransientRewardEnvConfig 保持一致）
    # ════════════════════════════════════════════════════════════════
    terrain_roughness: float = 1.0

    # ════════════════════════════════════════════════════════════════
    # 阶段化奖励参数（与 TransientRewardEnvConfig 保持一致）
    # ════════════════════════════════════════════════════════════════
    reward_steady_velocity_weight: float = 0.5
    reward_steady_variance_weight: float = 0.3
    reward_transient_trend_weight: float = 0.5
    reward_collapse_penalty: float = -50.0
    reward_velocity_scale: float = 2.0
    reward_variance_scale: float = 0.1
    reward_trend_scale: float = 1.0
    reward_global_scale: float = 1.0

    def __post_init__(self):
        """初始化后处理：设置基础配置"""
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # Eval Playbook 配置
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="transient_grid",
                impl_id="custom.transient.grid",
                params=TransientGridParams(
                    weight_scales=["L", "S", "NL", "NS"],
                    outage_walker_indices=[0, 1, 2],
                    outage_scales=["L", "S"],
                    trigger_step=300,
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
        env_args = super().to_harl_env_args()
        if "custom" not in env_args:
            env_args["custom"] = {}
        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs
        env_args["custom"]["terrain_roughness"] = self.terrain_roughness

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
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class TransientRewardAlgoConfig(BaseMAPPOAlgoConfig):
    """算法配置基类"""

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=True,
            fixed_order=True,
        )
    )


@dataclass
class TransientRewardTrainAlgoConfig(TransientRewardAlgoConfig):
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
class TransientRewardEvalAlgoConfig(TransientRewardAlgoConfig):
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
            n_eval_rollout_threads=10,
            eval_episodes=10,
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class TransientRewardRunConfig(HydraRunConfig):
    """
    MultiWalker 暂态奖励环境运行配置类
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = TransientRewardTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = TransientRewardEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    env_cfg: TransientRewardEnvConfig = field(default_factory=TransientRewardEnvConfig)
    eval_env_cfg: TransientRewardEvalEnvConfig = field(
        default_factory=TransientRewardEvalEnvConfig
    )

    train_algo_cfg: TransientRewardTrainAlgoConfig = field(
        default_factory=TransientRewardTrainAlgoConfig
    )
    eval_algo_cfg: TransientRewardEvalAlgoConfig = field(
        default_factory=TransientRewardEvalAlgoConfig
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-transient-reward",
            group="multiwalker",
            tags=["transient", "multiwalker", "phase-adaptive-reward"],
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

    def to_experiment(self) -> ExperimentConfig:
        """转换为 ExperimentConfig"""
        if self.mode == RunMode.TRAIN:
            env_cfg = self.env_cfg
            algo_cfg = self.train_algo_cfg
        else:
            env_cfg = self.eval_env_cfg
            algo_cfg = self.eval_algo_cfg

        return ExperimentConfig(
            env_id=self._env_id,
            env_cfg=env_cfg,
            algo_id=self._algo_id,
            algo_cfg=algo_cfg,
            wandb=getattr(self, "wandb", None),
        )
