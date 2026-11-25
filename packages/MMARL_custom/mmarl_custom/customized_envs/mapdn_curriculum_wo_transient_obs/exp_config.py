"""
MAPDN Curriculum W/O Transient Obs 环境配置

消融实验配置：去掉暂态观测（voltage 和 dv）
- 继承 MapdnTransientCurriculumEnvConfig
- 保持 transient_reward_enabled=True（保留 phase reward）
- 使用精简观测（只包含 phase，不包含 voltage 和 dv）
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
from mmarl_custom.customized_envs.mapdn_transient_curriculum.exp_config import (
    MapdnTransientCurriculumEnvConfig,
    MapdnCurriculumEvalEnvConfig,
    MapdnTransientCurriculumTrainAlgoConfig,
    MapdnTransientCurriculumEvalAlgoConfig,
)


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mmarl.framework.core.configs.configs import ExperimentConfig


# ════════════════════════════════════════════════════════════════
# 环境配置：训练用
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnCurriculumWoTransientObsEnvConfig(MapdnTransientCurriculumEnvConfig):
    """
    MAPDN Curriculum W/O Transient Obs 环境配置（训练）

    继承 MapdnTransientCurriculumEnvConfig，保持 phase reward 启用。
    观测空间通过 Override 的 Interface 控制（只包含 phase，不包含 voltage 和 dv）。
    """

    # 保持 phase reward 启用
    transient_reward_enabled: bool = True
    extended_obs_enabled: bool = True


# ════════════════════════════════════════════════════════════════
# 环境配置：评估用
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnCurriculumWoTransientObsEvalEnvConfig(MapdnCurriculumEvalEnvConfig):
    """
    MAPDN Curriculum W/O Transient Obs 环境评估配置

    继承 MapdnTransientEvalEnvConfig，保持 phase reward 启用。
    """

    # 保持 phase reward 启用
    transient_reward_enabled: bool = True
    extended_obs_enabled: bool = True


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnCurriculumWoTransientObsConfig(HydraRunConfig):
    """
    MAPDN Curriculum W/O Transient Obs 运行配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = MapdnTransientCurriculumTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = MapdnTransientCurriculumEvalAlgoConfig
    _env_id: ClassVar = EnvId.MAPDN
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值（嵌套结构）
    # ════════════════════════════════════════════════════════════════
    env_cfg: MapdnCurriculumWoTransientObsEnvConfig = field(
        default_factory=MapdnCurriculumWoTransientObsEnvConfig
    )
    eval_env_cfg: MapdnCurriculumWoTransientObsEvalEnvConfig = field(
        default_factory=MapdnCurriculumWoTransientObsEvalEnvConfig
    )
    train_algo_cfg: MapdnTransientCurriculumTrainAlgoConfig = field(
        default_factory=MapdnTransientCurriculumTrainAlgoConfig
    )
    eval_algo_cfg: MapdnTransientCurriculumEvalAlgoConfig = field(
        default_factory=MapdnTransientCurriculumEvalAlgoConfig
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-mapdn-transient-curriculum",
            group="ablation",
            tags=["curriculum", "mapdn", "wo_transient_obs"],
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
