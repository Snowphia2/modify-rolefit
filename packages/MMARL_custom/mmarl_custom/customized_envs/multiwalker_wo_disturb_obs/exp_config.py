"""
MultiWalker W/O Disturb Obs 环境配置

继承 ContinuousEnvConfig，保持 reward_mode="phase_reward" 和课程学习配置不变。
唯一区别：使用精简观测（去掉 weight 和 one-hot）。
"""

from dataclasses import dataclass, field
from typing import ClassVar

from mmarl.framework.core.configs.algo_configs import (
    MultiAlgoEvalConfig,
)
from mmarl.framework.core.configs.configs import (
    WandbConfig,
    CheckpointConfig,
    ExperimentConfig,
    SweepConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core import EnvId, AlgoId

# ════════════════════════════════════════════════════════════════
# 导入父类配置
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    ContinuousEnvConfig,
    ContinuousEvalEnvConfig,
    ContinuousTrainAlgoConfig,
    ContinuousEvalAlgoConfig,
)

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)


# ════════════════════════════════════════════════════════════════
# 环境配置：训练用
# ════════════════════════════════════════════════════════════════


@dataclass
class WoDisturbObsEnvConfig(ContinuousEnvConfig):
    """
    W/O Disturb Obs 环境配置（训练）

    继承 ContinuousEnvConfig，保持所有配置不变。
    唯一区别：使用精简观测（通过 Override 实现）。
    """

    pass  # 所有配置继承自父类


# ════════════════════════════════════════════════════════════════
# 环境配置：评估用
# ════════════════════════════════════════════════════════════════


@dataclass
class WoDisturbObsEvalEnvConfig(ContinuousEvalEnvConfig):
    """
    W/O Disturb Obs 环境评估配置

    继承 ContinuousEvalEnvConfig，保持所有配置不变。
    """

    pass  # 所有配置继承自父类


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class WoDisturbObsRunConfig(HydraRunConfig):
    """W/O Disturb Obs 环境运行配置类"""

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = ContinuousTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = ContinuousEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════
    env_cfg: WoDisturbObsEnvConfig = field(
        default_factory=WoDisturbObsEnvConfig
    )
    eval_env_cfg: WoDisturbObsEvalEnvConfig = field(
        default_factory=WoDisturbObsEvalEnvConfig
    )

    train_algo_cfg: ContinuousTrainAlgoConfig = field(
        default_factory=ContinuousTrainAlgoConfig
    )
    eval_algo_cfg: ContinuousEvalAlgoConfig = field(
        default_factory=ContinuousEvalAlgoConfig
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-transient-continuous",
            group="multiwalker",
            tags=["transient", "continuous", "wo_disturb_obs"],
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
    multi_algo_eval: MultiAlgoEvalConfig = field(
        default_factory=MultiAlgoEvalConfig
    )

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
    "WoDisturbObsEnvConfig",
    "WoDisturbObsEvalEnvConfig",
    "WoDisturbObsRunConfig",
]
