"""
gamma999 标准训练实验配置

标准训练配置：
- scenario: "default" (使用 custom 环境)
- 地形: 全程 terrain 类型
- gamma: 0.999 (而非默认的 0.99)
- Metrics: 使用默认的 4 个 Metrics
- 无 playbooks: 不注入任何事件
"""

from dataclasses import dataclass, field
from typing import Any

from mmarl.framework.core import (
    EnvId,
    AlgoId,
    ExperimentConfig,
)
from mmarl.framework.core.algo_configs import BaseMAPPOAlgoConfig, PPOParamConfig
from mmarl.framework.core.configs import (
    WandbConfig,
)
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class Gamma999EnvConfig(MultiWalkerEnvConfig):
    """
    gamma999 环境配置

    使用 custom 环境，配置全程 terrain 地形。
    """

    def __init__(self):
        super().__init__()
        # 基础配置
        self.scenario = "default"
        self.terrain_length = 600
        self.max_cycles = 500
        self.n_walkers = 3

        # 使用默认 Metrics（调用基类方法）
        self.metric_cfgs = self.get_default_metric_specs()

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        覆写父类方法，添加 terrain_config 配置。
        """
        # 调用父类方法获取基础 env_args
        env_args = super().to_harl_env_args()

        # 添加 terrain_config：全程 terrain 类型
        env_args["terrain_config"] = [{"type": "terrain", "length": 600}]

        return env_args


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class Gamma999AlgoConfig(BaseMAPPOAlgoConfig):
    """
    gamma999 算法配置

    继承 BaseMAPPOAlgoConfig，设置 gamma=0.999。
    """

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.999,  # 关键修改：从默认的 0.99 改为 0.999
            share_param=True,
            fixed_order=True,
        )
    )


# ════════════════════════════════════════════════════════════════
# 实验配置实例
# ════════════════════════════════════════════════════════════════
# ════════════════════════════════════════════════════════════════
# Wandb 配置
# ════════════════════════════════════════════════════════════════

wandb_cfg = WandbConfig(
    enabled=True,
    project="mmarl-basin-of-attraction",
    group="demo",
    tags=["basin_test"],
    sync_tensorboard=True,
)
experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=Gamma999EnvConfig(),
    algo_id=AlgoId.MAPPO,
    algo_cfg=Gamma999AlgoConfig(),
    wandb=wandb_cfg,
)
