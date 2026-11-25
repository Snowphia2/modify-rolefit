"""
sweep_250723_mappo 实验配置

基于 sweep 配置生成的实验配置：
- scenario: "raw" (使用 custom 环境，启用 use_angle_reward)
- terminate_reward: -10 (而非默认的 -100)
- max_cycles: 1000 (而非默认的 500)
- terrain_length: 600 (而非默认的 200)
- gamma: 0.999 (而非默认的 0.99)
- ppo_epoch: 5 (而非默认的 10)
- actor_num_mini_batch: 2 (而非默认的 1)
- lr: 0.0001 (而非默认的 0.0005)
- Metrics: 使用默认的 4 个 Metrics
- 无 playbooks: 不注入任何事件

https://wandb.ai/yuzh2001-iscas/harl_full_sweep/runs/4eij919y/overview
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
from mmarl.framework.core.configs import ModelConfig
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class Sweep250723MappoEnvConfig(MultiWalkerEnvConfig):
    """
    sweep_250723_mappo 环境配置

    基于 sweep 配置，显式设置与默认值不同的参数。
    """

    def __init__(self):
        super().__init__()
        # ════════════════════════════════════════════════════════════════
        # 需要显式设置的参数（与默认值不同）
        # ════════════════════════════════════════════════════════════════
        self.scenario = "raw"  # 默认: "default"
        self.terminate_reward = -10.0  # 默认: -100.0
        self.max_cycles = 1000  # 默认: 500
        self.terrain_length = 600  # 默认: 200
        self.use_angle_reward = True  # 默认: False
        self.reward_factor = 0.5  # 默认: None

        # ════════════════════════════════════════════════════════════════
        # 使用默认值的参数（无需显式设置）
        # ════════════════════════════════════════════════════════════════
        # n_walkers: 3 (默认值)
        # position_noise: 1e-3 (默认值)
        # angle_noise: 1e-3 (默认值)
        # forward_reward: 1.0 (默认值)
        # fall_reward: -10.0 (默认值)
        # shared_reward: True (默认值)
        # terminate_on_fall: True (默认值)
        # remove_on_fall: False (默认值)
        # talk: False (默认值)
        # disturbs: 所有都是 False (默认值)

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = self.get_default_metric_specs()

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        覆写父类方法，添加 terrain_config 配置（如果需要）。
        注意：scenario="raw" 时，terrain_config 可能由环境内部处理。
        """
        env_args = super().to_harl_env_args()

        # 如果需要自定义地形配置，可以在这里添加
        # 例如：env_args["terrain_config"] = [{"type": "terrain", "length": 600}]

        return env_args


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class Sweep250723MappoAlgoConfig(BaseMAPPOAlgoConfig):
    """
    sweep_250723_mappo 算法配置

    继承 BaseMAPPOAlgoConfig，显式设置与默认值不同的参数。
    """

    model: ModelConfig = field(  # type: ignore[assignment]
        default_factory=lambda: ModelConfig(
            lr=0.0001,  # 默认: 0.0005
        )
    )

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.999,  # 默认: 0.99
            ppo_epoch=5,  # 默认: 10
            actor_num_mini_batch=2,  # 默认: 1
            share_param=True,  # 默认值，显式设置以保持清晰
            fixed_order=True,  # 默认值，显式设置以保持清晰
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
    group="sweep_250723",
    tags=["sweep", "mappo"],
    sync_tensorboard=True,
)
experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=Sweep250723MappoEnvConfig(),
    algo_id=AlgoId.MAPPO,
    algo_cfg=Sweep250723MappoAlgoConfig(),
    wandb=wandb_cfg,
)
