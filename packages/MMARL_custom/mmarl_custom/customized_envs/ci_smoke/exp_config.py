"""
CI 冒烟测试配置

最小化配置，用于 new_arch 的 uv run -m 流程验证。
"""

from dataclasses import dataclass, field

from mmarl.framework.core.configs.configs import (
    BaseEnvConfig,
    BaseAlgoConfig,
    WandbConfig,
    TrainConfig,
    EvalConfig,
    CheckpointConfig,
)
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId
from mmarl.framework.core.configs.hydra_config import HydraRunConfig


# ════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════


@dataclass
class CiSmokeEnvConfig(BaseEnvConfig):
    """CI 冒烟环境配置"""

    env_id: EnvId = EnvId.PETTINGZOO_MW
    max_cycles: int = 2
    scenario: str = "ci_smoke"


# ════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════


@dataclass
class CiSmokeAlgoConfig(BaseAlgoConfig):
    """CI 冒烟算法配置"""

    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            n_rollout_threads=1,
            num_env_steps=2,
            episode_length=2,
            log_interval=1,
            eval_interval=1,
        )
    )
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=1,
            eval_episodes=1,
        )
    )


@dataclass
class CiSmokeTrainAlgoConfig(CiSmokeAlgoConfig):
    """训练算法配置"""


@dataclass
class CiSmokeEvalAlgoConfig(CiSmokeAlgoConfig):
    """评估算法配置"""


# ════════════════════════════════════════════════════════
# Hydra 配置
# ════════════════════════════════════════════════════════


@dataclass
class CiSmokeConfig(HydraRunConfig):
    """CI 冒烟 Hydra 配置"""

    env_cfg: CiSmokeEnvConfig = field(default_factory=CiSmokeEnvConfig)
    train_algo_cfg: CiSmokeTrainAlgoConfig = field(
        default_factory=CiSmokeTrainAlgoConfig
    )
    eval_algo_cfg: CiSmokeEvalAlgoConfig = field(default_factory=CiSmokeEvalAlgoConfig)
    wandb: WandbConfig = field(default_factory=lambda: WandbConfig(enabled=False))
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=None)
    )
