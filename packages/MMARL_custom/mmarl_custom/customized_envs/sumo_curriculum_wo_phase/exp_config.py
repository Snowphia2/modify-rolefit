"""
SUMO Curriculum W/O Phase 环境配置

消融实验配置：去掉 phase indicator 和 phase reward
- 继承 SumoCurriculumEnvConfig
- 设置 transient_reward_enabled=False（禁用 phase reward）
- 使用精简观测（只包含 t_max 和 dt_max，不包含 phase）
"""

from dataclasses import dataclass, field
from typing import ClassVar

from mmarl.framework.core.configs.configs import (
    WandbConfig,
    CheckpointConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core import EnvId, AlgoId

# 导入父类配置
from mmarl_custom.customized_envs.sumo_curriculum.exp_config import (
    SumoCurriculumEnvConfig,
    SumoCurriculumEvalEnvConfig,
    SumoCurriculumTrainAlgoConfig,
    SumoCurriculumEvalAlgoConfig,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mmarl.framework.core.configs.configs import ExperimentConfig

# ════════════════════════════════════════════════════════════════
# 环境配置：训练用
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoCurriculumWoPhaseEnvConfig(SumoCurriculumEnvConfig):
    """
    SUMO Curriculum W/O Phase 环境配置（训练）

    继承 SumoCurriculumEnvConfig，禁用 phase reward。
    观测空间通过 Override 的 Interface 控制（只包含 t_max 和 dt_max）。
    """

    # 禁用 phase reward
    transient_reward_enabled: bool = False


# ════════════════════════════════════════════════════════════════
# 环境配置：评估用
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoCurriculumWoPhaseEvalEnvConfig(SumoCurriculumEvalEnvConfig):
    """
    SUMO Curriculum W/O Phase 环境评估配置

    继承 SumoCurriculumEvalEnvConfig，禁用 phase reward。
    """

    # 禁用 phase reward
    transient_reward_enabled: bool = False


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoCurriculumWoPhaseConfig(HydraRunConfig):
    """
    SUMO Curriculum W/O Phase 运行配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = SumoCurriculumTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = SumoCurriculumEvalAlgoConfig
    _env_id: ClassVar = EnvId.SUMO
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值（嵌套结构）
    # ════════════════════════════════════════════════════════════════
    env_cfg: SumoCurriculumWoPhaseEnvConfig = field(
        default_factory=SumoCurriculumWoPhaseEnvConfig
    )
    eval_env_cfg: SumoCurriculumWoPhaseEvalEnvConfig = field(
        default_factory=SumoCurriculumWoPhaseEvalEnvConfig
    )
    train_algo_cfg: SumoCurriculumTrainAlgoConfig = field(
        default_factory=SumoCurriculumTrainAlgoConfig
    )
    eval_algo_cfg: SumoCurriculumEvalAlgoConfig = field(
        default_factory=SumoCurriculumEvalAlgoConfig
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-curriculum",
            group="ablation",
            tags=["curriculum", "sumo", "wo_phase"],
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
