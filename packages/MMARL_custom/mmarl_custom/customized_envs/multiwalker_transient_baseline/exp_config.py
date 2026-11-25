"""
MultiWalker 暂态 Baseline 环境配置

使用原始 31 维观测 + Curriculum Learning，复用 transient 的 playbook 组件。

关键差异：
- baseline_compatible_obs = True（使用原始 31 维观测）
- 其他配置与 transient 保持一致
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
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core import EnvId, AlgoId
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig

# ════════════════════════════════════════════════════════════════
# 复用 transient 的组件
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.curriculum_playbook import (
    CurriculumPlaybookParams,
    CurriculumStageParams,
    EventType,
)


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


@dataclass
class TransientBaselineEnvConfig(MultiWalkerEnvConfig):
    """
    MultiWalker 暂态 Baseline 环境配置（训练）

    关键差异：baseline_compatible_obs = True（使用原始 31 维观测）

    使用课程学习策略：
    - 阶段 1 (0-20M)：无扰动
    - 阶段 2 (20M-30M)：PackageWeightChange
    - 阶段 3 (30M-40M)：WalkerOutage
    """

    # ════════════════════════════════════════════════════════════════
    # 【关键差异】Baseline 兼容模式：启用时只输出原始 31 维观测
    # ════════════════════════════════════════════════════════════════
    baseline_compatible_obs: bool = True

    # ════════════════════════════════════════════════════════════════
    # 地形起伏参数：控制地形随机起伏的倍数
    # ════════════════════════════════════════════════════════════════
    terrain_roughness: float = 1.0  # 地形起伏倍数（默认 2 倍）

    def __post_init__(self):
        """初始化后处理：设置基础配置"""
        # ════════════════════════════════════════════════════════════════
        # 基础配置（与 transient 保持一致）
        # ════════════════════════════════════════════════════════════════
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：复用 transient 的课程学习 Playbook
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
        # Metrics 配置：使用默认 metrics（不包含暂态判定）
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = self.get_default_metric_specs()

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        覆写父类方法，将 baseline_compatible_obs 和 terrain_roughness 放入 custom 字典。
        """
        env_args = super().to_harl_env_args()

        if "custom" not in env_args:
            env_args["custom"] = {}
        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs
        env_args["custom"]["terrain_roughness"] = self.terrain_roughness

        return env_args


@dataclass
class TransientBaselineEvalEnvConfig(MultiWalkerEnvConfig):
    """
    MultiWalker 暂态 Baseline 环境评估配置

    与训练配置相同，使用原始 31 维观测。
    """

    baseline_compatible_obs: bool = True

    # ════════════════════════════════════════════════════════════════
    # 地形起伏参数（与 TransientBaselineEnvConfig 保持一致）
    # ════════════════════════════════════════════════════════════════
    terrain_roughness: float = 1.0

    def __post_init__(self):
        """初始化后处理：设置基础配置"""
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3

        # Eval 不使用 Playbook（评估时不触发扰动）
        self.metric_cfgs = self.get_default_metric_specs()

    def to_harl_env_args(self) -> dict[str, Any]:
        """转换为 HARL 期望的 env_args 结构"""
        env_args = super().to_harl_env_args()

        if "custom" not in env_args:
            env_args["custom"] = {}
        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs
        env_args["custom"]["terrain_roughness"] = self.terrain_roughness

        return env_args


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class TransientBaselineAlgoConfig(BaseMAPPOAlgoConfig):
    """暂态 Baseline 算法配置"""

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=True,
            fixed_order=True,
        )
    )


@dataclass
class TransientBaselineTrainAlgoConfig(TransientBaselineAlgoConfig):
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
class TransientBaselineEvalAlgoConfig(TransientBaselineAlgoConfig):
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
class TransientBaselineRunConfig(HydraRunConfig):
    """
    MultiWalker 暂态 Baseline 运行配置类

    关键差异：baseline_compatible_obs = True
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = TransientBaselineTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = TransientBaselineEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════
    env_cfg: TransientBaselineEnvConfig = field(
        default_factory=TransientBaselineEnvConfig
    )
    eval_env_cfg: TransientBaselineEvalEnvConfig = field(
        default_factory=TransientBaselineEvalEnvConfig
    )

    train_algo_cfg: TransientBaselineTrainAlgoConfig = field(
        default_factory=TransientBaselineTrainAlgoConfig
    )
    eval_algo_cfg: TransientBaselineEvalAlgoConfig = field(
        default_factory=TransientBaselineEvalAlgoConfig
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-transient-baseline",
            group="multiwalker",
            tags=["transient-baseline", "curriculum", "31dim-obs"],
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

        # 获取 run_group（如果存在）
        from mmarl.framework.core.configs.configs import RunGroupConfig
        run_group = getattr(self, "run_group", None)
        
        return ExperimentConfig(
            env_id=self._env_id,
            env_cfg=env_cfg,
            algo_id=self._algo_id,
            algo_cfg=algo_cfg,
            wandb=getattr(self, "wandb", None),
            run_group=run_group if run_group is not None else RunGroupConfig(),
        )
