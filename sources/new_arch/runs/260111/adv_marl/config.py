"""
adv_marl 运行配置

基于图中指定的 MAPPO 超参数：
- share_param=False
- clip_param=0.05
- 其他参数保持图中默认值

环境配置：
- baseline_compatible_obs=True（原始 31 维观测）
- reward_mode=pettingzoo_original（原始奖励）
- 不启用课程学习（无扰动）
- 训练 20M 步
"""

from dataclasses import dataclass, field
import hydra
from hydra.core.config_store import ConfigStore
from typing import ClassVar

from mmarl_custom.customized_envs.multiwalker_transient_continuous import (
    MultiWalkerTransientContinuousEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    ContinuousEnvConfig,
    ContinuousEvalEnvConfig,
    ContinuousAlgoConfig,
    ContinuousRunConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import (
    TrainConfig,
    EvalConfig,
    SeedConfig,
    DeviceConfig,
    ModelConfig,
)


# ════════════════════════════════════════════════════════════════
# 算法配置：adv_marl 超参数
# ════════════════════════════════════════════════════════════════


@dataclass
class AdvMarlAlgoConfig(ContinuousAlgoConfig):
    """
    adv_marl 算法配置基类

    关键超参数（图中指定）：
    - share_param=False（不共享参数）
    - clip_param=0.05（PPO 裁剪参数）
    - ppo_epoch=5（PPO 迭代次数）
    - gamma=0.99（折扣因子）
    - lr=0.0005, critic_lr=0.0005（学习率）
    - hidden_sizes=[128, 128]（网络隐藏层尺寸）
    - use_feature_normalization=True（特征归一化）
    """

    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            hidden_sizes=[128, 128],
            activation_func="relu",
            use_feature_normalization=True,
            initialization_method="orthogonal_",
            lr=0.0005,  # Actor 学习率
            critic_lr=0.0005,  # Critic 学习率
            recurrent_n=1,
        )
    )

    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=False,  # 关键变更：不共享参数
            clip_param=0.05,  # 关键变更：裁剪参数 0.05
            fixed_order=True,
            ppo_epoch=5,
            critic_epoch=5,
            use_clipped_value_loss=True,
            entropy_coef=0.01,
            value_loss_coef=1.0,
            use_max_grad_norm=True,
            max_grad_norm=10.0,
            use_gae=True,
            gae_lambda=0.95,
            use_huber_loss=True,
            huber_delta=10.0,
            action_aggregation="prod",
        )
    )


@dataclass
class AdvMarlTrainAlgoConfig(AdvMarlAlgoConfig):
    """训练算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=20_000_000,  # 训练 20M 步
        )
    )


@dataclass
class AdvMarlEvalAlgoConfig(AdvMarlAlgoConfig):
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
            n_eval_rollout_threads=15,
            eval_episodes=15,
        )
    )


# ════════════════════════════════════════════════════════════════
# 环境配置：原始观测 + 原始奖励 + 无课程学习
# ════════════════════════════════════════════════════════════════


@dataclass
class AdvMarlEnvConfig(ContinuousEnvConfig):
    """
    adv_marl 环境配置（训练）

    关键设置：
    - baseline_compatible_obs=True（原始 31 维观测）
    - reward_mode=pettingzoo_original（原始奖励）
    - 不启用课程学习（playbook stages 为空）
    """

    baseline_compatible_obs: bool = True
    reward_mode: str = "pettingzoo_original"

    def __post_init__(self) -> None:
        """初始化后处理：设置基础配置，禁用课程学习"""
        # ════════════════════════════════════════════════════════════════
        # 基础配置
        # ════════════════════════════════════════════════════════════════
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1000
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：禁用课程学习（stages 为空）
        # ════════════════════════════════════════════════════════════════
        from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
        from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_curriculum_playbook import (
            ContinuousCurriculumParams,
        )

        self.playbook_specs = [
            PlaybookSpec(
                name="continuous_curriculum",
                impl_id="custom.continuous.curriculum",
                params=ContinuousCurriculumParams(
                    stages=[],  # 空列表：不启用课程学习
                    min_trigger_step=200,
                    disturbance_duration=300,
                    weight_min=0.2,
                    weight_max=2.0,
                    outage_reduction=0.8,
                ),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = [
            *self.get_default_metric_specs(),
        ]


@dataclass
class AdvMarlEvalEnvConfig(ContinuousEvalEnvConfig):
    """
    adv_marl 环境配置（评估）

    关键设置：
    - baseline_compatible_obs=True（原始 31 维观测）
    - reward_mode=pettingzoo_original（原始奖励）
    """

    baseline_compatible_obs: bool = True
    reward_mode: str = "pettingzoo_original"

    def __post_init__(self) -> None:
        """初始化后处理"""
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 2000
        self.n_walkers = 3

        # ════════════════════════════════════════════════════════════════
        # Eval Playbook 配置：保持评估用的网格测试
        # ════════════════════════════════════════════════════════════════
        from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
        from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_grid_playbook import (
            ContinuousGridParams,
            DisturbanceWindow,
        )

        self.eval_playbook_specs = [
            PlaybookSpec(
                name="continuous_grid",
                impl_id="custom.continuous.grid",
                params=ContinuousGridParams(
                    num_weight_groups=12,
                    weight_min=0.2,
                    weight_max=2.0,
                    outage_walker_indices=[0, 1, 2],
                    outage_reduction=0.8,
                    windows=[
                        DisturbanceWindow(trigger_step=200, restore_step=700),
                        DisturbanceWindow(trigger_step=1200, restore_step=1700),
                    ],
                ),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = [
            *self.get_default_metric_specs(),
        ]


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class AdvMarlRunConfig(ContinuousRunConfig):
    """adv_marl 运行配置类"""

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（覆盖父类）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = AdvMarlTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = AdvMarlEvalAlgoConfig

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值（覆盖父类）
    # ════════════════════════════════════════════════════════════════
    env_cfg: AdvMarlEnvConfig = field(default_factory=AdvMarlEnvConfig)
    eval_env_cfg: AdvMarlEvalEnvConfig = field(default_factory=AdvMarlEvalEnvConfig)

    train_algo_cfg: AdvMarlTrainAlgoConfig = field(
        default_factory=AdvMarlTrainAlgoConfig
    )
    eval_algo_cfg: AdvMarlEvalAlgoConfig = field(default_factory=AdvMarlEvalAlgoConfig)


# ════════════════════════════════════════════════════════════════
# Hydra 入口
# ════════════════════════════════════════════════════════════════


@dataclass
class RunConfig(AdvMarlRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
