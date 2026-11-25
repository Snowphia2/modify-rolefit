"""
MultiWalker 暂态环境配置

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
    ExperimentConfig,
    SweepConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core import EnvId, AlgoId
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig

# ════════════════════════════════════════════════════════════════
# 【关键】导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from .overrides.metrics import TransientPhaseMetric  # noqa: F401

# ════════════════════════════════════════════════════════════════
# 导入课程学习组件
# ════════════════════════════════════════════════════════════════
from .overrides.curriculum_playbook import (
    CurriculumPlaybookParams,
    CurriculumStageParams,
    EventType,
)
from .overrides.transient_grid_playbook import TransientGridParams


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class TransientEnvConfig(MultiWalkerEnvConfig):
    """
    MultiWalker 暂态环境配置（训练）

    使用课程学习策略：
    - 阶段 1 (0-20M)：无扰动
    - 阶段 2 (20M-30M)：PackageWeightChange
    - 阶段 3 (30M-40M)：WalkerOutage
    """

    # ════════════════════════════════════════════════════════════════
    # Baseline 兼容模式：启用时只输出原始 31 维观测
    # ════════════════════════════════════════════════════════════════
    baseline_compatible_obs: bool = False

    # ════════════════════════════════════════════════════════════════
    # 暂态地形配置
    # ════════════════════════════════════════════════════════════════
    transient_terrain_enabled: bool = False  # 是否启用暂态地形
    transient_terrain_angle_min: float = 2.0  # 最小坡度（度）
    transient_terrain_angle_max: float = 10.0  # 最大坡度（度）
    transient_terrain_length_multiplier: float = (
        1.3  # 最小段长度倍数（相对于 package_length）
    )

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
                            trigger_prob=0.05,  # 5% 概率触发
                        ),
                        # 阶段 3：30M-40M 步，WalkerOutage
                        CurriculumStageParams(
                            start_step=30_000_000,
                            end_step=40_000_000,
                            event_type=EventType.OUTAGE,
                            trigger_prob=0.05,  # 5% 概率触发
                        ),
                    ],
                    # 默认使用 L/S/NL/NS 四个尺度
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

        覆写父类方法，将 baseline_compatible_obs 放入 custom 字典。
        """
        # 调用父类方法获取基础字典
        env_args = super().to_harl_env_args()

        # 将 baseline_compatible_obs 放入 custom 字典
        if "custom" not in env_args:
            env_args["custom"] = {}
        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs

        # 传递暂态地形配置
        env_args["custom"]["transient_terrain_enabled"] = self.transient_terrain_enabled
        env_args["custom"]["transient_terrain_angle_min"] = (
            self.transient_terrain_angle_min
        )
        env_args["custom"]["transient_terrain_angle_max"] = (
            self.transient_terrain_angle_max
        )
        env_args["custom"]["transient_terrain_length_multiplier"] = (
            self.transient_terrain_length_multiplier
        )

        return env_args


@dataclass
class TransientEvalEnvConfig(MultiWalkerEnvConfig):
    """
    MultiWalker 暂态环境评估配置

    使用参数网格测试不同扰动参数组合下的性能：
    - Weight: 4 种（L/S/NL/NS）
    - Outage: 3 walker × 2 幅度（L/S）= 6 种
    - 每次只启用一个扰动：4 Weight + 6 Outage = 10 个
    """

    # ════════════════════════════════════════════════════════════════
    # Baseline 兼容模式：启用时只输出原始 31 维观测
    # ════════════════════════════════════════════════════════════════
    baseline_compatible_obs: bool = False

    # ════════════════════════════════════════════════════════════════
    # 暂态地形配置
    # ════════════════════════════════════════════════════════════════
    transient_terrain_enabled: bool = False  # 是否启用暂态地形
    transient_terrain_angle_min: float = 2.0  # 最小坡度（度）
    transient_terrain_angle_max: float = 10.0  # 最大坡度（度）
    transient_terrain_length_multiplier: float = (
        1.3  # 最小段长度倍数（相对于 package_length）
    )

    def __post_init__(self):
        """初始化后处理：设置基础配置"""
        # ════════════════════════════════════════════════════════════════
        # 基础配置（与训练保持一致）
        # ════════════════════════════════════════════════════════════════
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # Eval Playbook 配置：使用参数网格（单扰动模式，10 种组合）
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="transient_grid",
                impl_id="custom.transient.grid",
                params=TransientGridParams(
                    weight_scales=["L", "S", "NL", "NS"],  # 4 种
                    outage_walker_indices=[0, 1, 2],  # 3 walker
                    outage_scales=["L", "S"],  # 2 幅度 → 3×2=6 种
                    trigger_step=500,  # 500 步后启动扰动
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

        覆写父类方法，将 baseline_compatible_obs 放入 custom 字典。
        """
        # 调用父类方法获取基础字典
        env_args = super().to_harl_env_args()

        # 将 baseline_compatible_obs 放入 custom 字典
        if "custom" not in env_args:
            env_args["custom"] = {}
        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs

        # 传递暂态地形配置
        env_args["custom"]["transient_terrain_enabled"] = self.transient_terrain_enabled
        env_args["custom"]["transient_terrain_angle_min"] = (
            self.transient_terrain_angle_min
        )
        env_args["custom"]["transient_terrain_angle_max"] = (
            self.transient_terrain_angle_max
        )
        env_args["custom"]["transient_terrain_length_multiplier"] = (
            self.transient_terrain_length_multiplier
        )

        return env_args


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class TransientAlgoConfig(BaseMAPPOAlgoConfig):
    """
    MultiWalker 暂态算法配置

    使用默认 MAPPO 配置。
    """

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=True,
            fixed_order=True,
        )
    )


@dataclass
class TransientTrainAlgoConfig(TransientAlgoConfig):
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
class TransientEvalAlgoConfig(TransientAlgoConfig):
    """
    评估算法配置

    使用 10 个并行环境，覆盖 10 种单扰动参数组合：
    - 4 Weight（L/S/NL/NS）
    - 6 Outage（3 walker × 2 幅度）
    """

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
            n_eval_rollout_threads=10,  # 10 个并行环境，覆盖 10 种单扰动组合
            eval_episodes=10,  # 每个参数组合测试 1 次
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 配置类（使用嵌套结构）
# ════════════════════════════════════════════════════════════════


@dataclass
class TransientEnvRunConfig(HydraRunConfig):
    """
    MultiWalker 暂态环境运行配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = TransientTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = TransientEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    # 环境配置（嵌套，根据 mode 动态选择）
    env_cfg: TransientEnvConfig = field(default_factory=TransientEnvConfig)
    eval_env_cfg: TransientEvalEnvConfig = field(default_factory=TransientEvalEnvConfig)

    # 算法配置（嵌套，直接存储 Train/Eval 实例）
    train_algo_cfg: TransientTrainAlgoConfig = field(
        default_factory=TransientTrainAlgoConfig
    )
    eval_algo_cfg: TransientEvalAlgoConfig = field(
        default_factory=TransientEvalAlgoConfig
    )

    # Wandb 配置（嵌套）
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-transient",
            group="multiwalker",
            tags=["transient", "multiwalker"],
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

    # Sweep 配置（mode=sweep 使用）
    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="sweep.yaml",
            n_agents=4,
            agent_delay=1,
        )
    )

    def to_experiment(self) -> ExperimentConfig:
        """
        转换为 ExperimentConfig

        覆写父类方法，根据 mode 选择对应的环境配置和算法配置。
        """
        # ─────────────────────────────────────────────────────────────
        # 根据 mode 选择环境配置和算法配置
        # ─────────────────────────────────────────────────────────────
        if self.mode == RunMode.TRAIN:
            env_cfg = self.env_cfg
            algo_cfg = self.train_algo_cfg
        else:
            env_cfg = self.eval_env_cfg
            algo_cfg = self.eval_algo_cfg

        # ─────────────────────────────────────────────────────────────
        # 从类变量获取 env_id 和 algo_id
        # ─────────────────────────────────────────────────────────────
        env_id = self._env_id
        algo_id = self._algo_id

        # ─────────────────────────────────────────────────────────────
        # 获取 wandb 配置
        # ─────────────────────────────────────────────────────────────
        wandb = getattr(self, "wandb", None)

        return ExperimentConfig(
            env_id=env_id,
            env_cfg=env_cfg,
            algo_id=algo_id,
            algo_cfg=algo_cfg,
            wandb=wandb,
        )
