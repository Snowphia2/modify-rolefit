"""
disturb_env 默认配置

提供统一的配置类，用于 Hydra 和转换为 ExperimentConfig。
"""

from dataclasses import dataclass, field
from mmarl.framework.core.configs.algo_configs import BaseMAPPOAlgoConfig, PPOParamConfig
from mmarl.framework.core.configs.configs import (
    SeedConfig,
    DeviceConfig,
    TrainConfig,
    EvalConfig,
    ModelConfig,
    WandbConfig,
    CheckpointConfig,
    ExperimentConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
from mmarl.framework.core.env.plugins.optional.summaries import SummarySpec
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig

# 从 overrides 导入自定义组件
from .overrides import (
    RandomDisturbanceParams,
    DisturbanceGridParams,
    EpisodeSuccessParams,
    DisturbancePerformanceParams,
    DisturbanceRewardSummary,
    DisturbanceRewardSummaryParams,
)


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class DisturbEnvTrainEnvConfig(MultiWalkerEnvConfig):
    """
    扰动观测训练环境配置

    使用渐进式随机扰动策略：
    - 前 600 步：无扰动，让模型学习基本行走技能
    - 后 400 步：随机扰动，每个 step 都有概率触发摩擦力和质量变化
    """

    def __init__(self):
        super().__init__()
        # ════════════════════════════════════════════════════════════════
        # 需要显式设置的参数（与默认值不同）
        # ════════════════════════════════════════════════════════════════
        self.scenario = "raw"  # 默认: "default"
        self.terminate_reward = -10.0  # 默认: -100.0
        self.terrain_length = 600
        self.max_cycles = 1000  # 默认: 500
        self.use_angle_reward = True  # 默认: False
        self.reward_factor = 0.5  # 默认: None

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：训练时使用随机扰动
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="random_disturbance",
                impl_id="custom.disturb_env.random_disturbance",
                params=RandomDisturbanceParams(
                    warm_up_steps=600,  # 前 600 步无扰动
                    friction_prob=0.05,  # 5% 概率触发摩擦力变化
                    mass_prob=0.05,  # 5% 概率触发质量变化
                    friction_range=(1.5, 3.5),  # 摩擦力范围
                    mass_range=(0.5, 1.5),  # 质量范围
                ),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用默认 metrics
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = self.get_default_metric_specs()


class DisturbEnvEvalEnvConfig(MultiWalkerEnvConfig):
    """
    扰动观测评估环境配置

    使用参数网格测试不同扰动参数组合下的性能：
    - 摩擦力：[1.5, 2.0, 2.5, 3.0, 3.5]（5 个值）
    - 包裹质量：[0.5, 0.75, 1.0, 1.25, 1.5]（5 个值）
    - 总组合数：5 × 5 = 25 个
    """

    def __init__(self):
        super().__init__()
        # ════════════════════════════════════════════════════════════════
        # 需要显式设置的参数（与默认值不同）
        # ════════════════════════════════════════════════════════════════
        self.scenario = "default"  # 使用自定义环境
        self.max_cycles = 1000  # 默认: 500
        self.terrain_length = 600

        # ════════════════════════════════════════════════════════════════
        # Eval Playbook 配置：评估时使用参数网格
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="disturbance_grid",
                impl_id="custom.disturb_env.disturbance_grid",
                params=DisturbanceGridParams(
                    frictions=[1.5, 2.0, 2.5, 3.0, 3.5],
                    masses=[0.5, 0.75, 1.0, 1.25, 1.5],
                    trigger_step=50,  # 在 step 50 时触发扰动
                ),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：成功判断和扰动性能统计
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = [
            MetricSpec(
                name="episode_success",
                impl_id="custom.disturb_env.episode_success",
                params=EpisodeSuccessParams(),
            ),
            MetricSpec(
                name="disturbance_performance",
                impl_id="custom.disturb_env.disturbance_performance",
                params=DisturbancePerformanceParams(),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Summaries 配置：eval 完成后生成报告
        # ════════════════════════════════════════════════════════════════
        self.summary_specs = [
            SummarySpec(
                name="disturbance_reward",
                impl_cls=DisturbanceRewardSummary,
                params=DisturbanceRewardSummaryParams(),
            ),
        ]


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class DisturbEnvAlgoConfig(BaseMAPPOAlgoConfig):
    """
    扰动观测实验算法配置

    基于 MAPPO，使用默认参数。
    """

    model: ModelConfig = field(  # type: ignore[assignment]
        default_factory=lambda: ModelConfig(
            lr=0.0001,  # 默认: 0.0005
        )
    )

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.999,  # 默认值
            ppo_epoch=5,  # 默认: 10
            actor_num_mini_batch=2,  # 默认: 1
            share_param=True,  # 默认值
            fixed_order=True,  # 默认值
        )
    )


@dataclass
class DisturbEnvTrainAlgoConfig(DisturbEnvAlgoConfig):
    """
    训练算法配置
    """

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=60000000,
        )
    )


@dataclass
class DisturbEnvEvalAlgoConfig(DisturbEnvAlgoConfig):
    """
    评估算法配置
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
            n_eval_rollout_threads=25,  # 25 个并行环境，覆盖 25 个参数组合
            eval_episodes=25,  # 每个参数组合测试 1 次
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 配置类（使用嵌套结构）
# ════════════════════════════════════════════════════════════════


@dataclass
class DisturbEnvConfig(HydraRunConfig):
    """
    disturb_env 默认配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    可以直接嵌套使用 env_cfg 和 algo_cfg，符合 Hydra 最佳实践。

    命令行覆盖示例：
    - env_cfg.scenario=raw
    - algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    # 环境配置（嵌套，根据 mode 动态选择）
    train_env_cfg: DisturbEnvTrainEnvConfig = field(
        default_factory=DisturbEnvTrainEnvConfig
    )
    eval_env_cfg: DisturbEnvEvalEnvConfig = field(
        default_factory=DisturbEnvEvalEnvConfig
    )

    # 算法配置（嵌套，直接存储 Train/Eval 实例）
    train_algo_cfg: DisturbEnvTrainAlgoConfig = field(
        default_factory=DisturbEnvTrainAlgoConfig
    )
    eval_algo_cfg: DisturbEnvEvalAlgoConfig = field(
        default_factory=DisturbEnvEvalAlgoConfig
    )

    # Wandb 配置（嵌套）
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-disturb-with-obs",
            group="demo",
            tags=["disturbance", "observation"],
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

    def to_experiment(self) -> ExperimentConfig:
        """
        转换为 ExperimentConfig

        覆写父类方法，根据 mode 选择对应的环境配置和算法配置。
        """
        # ─────────────────────────────────────────────────────────────
        # 根据 mode 选择环境配置和算法配置
        # ─────────────────────────────────────────────────────────────
        if self.mode == RunMode.TRAIN:
            env_cfg = self.train_env_cfg
            algo_cfg = self.train_algo_cfg
        else:
            env_cfg = self.eval_env_cfg
            algo_cfg = self.eval_algo_cfg

        # ─────────────────────────────────────────────────────────────
        # 从实例属性获取 env_id 和 algo_id
        # ─────────────────────────────────────────────────────────────
        env_id = env_cfg.env_id
        algo_id = algo_cfg.algo_id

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
