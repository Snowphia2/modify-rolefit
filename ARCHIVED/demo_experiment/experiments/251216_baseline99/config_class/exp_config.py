"""
扰动观测实验配置

测试智能体在观测到环境扰动（摩擦力、包裹质量）情况下的表现。
训练时使用渐进式随机扰动策略，评估时使用参数网格测试。

═══════════════════════════════════════════════════════════════════
Run Group 机制说明
═══════════════════════════════════════════════════════════════════

结果保存位置：
- {当前目录}/results/{YYMMDD}/{HHmm}/{ss-mmm-env_name}/{job_type}/
- 例如：results/251217/1530/42-158-pettingzoo_mw/train/

Run Group 机制：
- 默认自动生成时间戳路径（YYMMDD/HHmm/ss-mmm-env_name）
- 一个 experiment = 一个配置 = 可完美复现
- 要改配置请复制整个 experiment 目录（保持完美复现）

目录结构：
- train/：训练结果（models/, logs/, config.json）
- eval/：评估结果（eval_results/）
- render/：渲染结果（videos/）

Checkpoint 加载：
- 使用 CheckpointConfig(from_experiment="实验名") 从另一个 experiment 加载
- 自动查找最新的 run_group 下的 train/models/
"""

from dataclasses import dataclass, field

from mmarl.framework.core import (
    EnvId,
    AlgoId,
    ExperimentConfig,
)
from mmarl.framework.core.algo_configs import BaseMAPPOAlgoConfig, PPOParamConfig
from mmarl.framework.core.configs import (
    SeedConfig,
    DeviceConfig,
    TrainConfig,
    EvalConfig,
    ModelConfig,
    WandbConfig,
    CheckpointConfig,
)
from mmarl.framework.core.env.playbooks import PlaybookSpec
from mmarl.framework.core.env.metrics import MetricSpec
from mmarl.framework.core.env.summaries import SummarySpec
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig

# 从实验目录的 overrides 导入自定义组件
from ..overrides import (
    RandomDisturbanceParams,
    DisturbanceGridParams,
    EpisodeSuccessParams,
    DisturbancePerformanceParams,
    DisturbanceRewardSummary,
    DisturbanceRewardSummaryParams,
)


class DisturbWithObsTrainEnvConfig(MultiWalkerEnvConfig):
    """
    扰动观测训练环境配置

    使用渐进式随机扰动策略：
    - 前 500 步：无扰动，让模型学习基本行走技能
    - 后 500 步：随机扰动，每个 step 都有概率触发摩擦力和质量变化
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
        # 使用默认值的参数（无需显式设置）
        # ════════════════════════════════════════════════════════════════
        # n_walkers: 3 (默认值)
        # position_noise: 1e-3 (默认值)
        # angle_noise: 1e-3 (默认值)
        # forward_reward: 1.0 (默认值)
        # terminate_reward: -100.0 (默认值)
        # fall_reward: -10.0 (默认值)
        # shared_reward: True (默认值)
        # terminate_on_fall: True (默认值)
        # remove_on_fall: False (默认值)
        # terrain_length: 200 (默认值)

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：训练时使用随机扰动
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="random_disturbance",
                impl_id="custom.251216_baseline99.random_disturbance",
                params=RandomDisturbanceParams(
                    warm_up_steps=600,  # 前 500 步无扰动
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


class DisturbWithObsEvalEnvConfig(MultiWalkerEnvConfig):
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
                impl_id="custom.251216_baseline99.disturbance_grid",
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
                impl_id="custom.251216_baseline99.episode_success",
                params=EpisodeSuccessParams(),
            ),
            MetricSpec(
                name="disturbance_performance",
                impl_id="custom.251216_baseline99.disturbance_performance",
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


@dataclass
class DisturbWithObsAlgoConfig(BaseMAPPOAlgoConfig):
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
class DisturbWithObsTrainAlgoConfig(DisturbWithObsAlgoConfig):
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
class DisturbWithObsEvalAlgoConfig(DisturbWithObsAlgoConfig):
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
# Wandb 配置（训练）
# ════════════════════════════════════════════════════════════════

train_wandb_cfg = WandbConfig(
    enabled=True,
    project="mmarl-disturb-with-obs",
    group="train",
    tags=["train", "disturbance", "observation"],
    sync_tensorboard=True,
)

# ════════════════════════════════════════════════════════════════
# Wandb 配置（评估）
# ════════════════════════════════════════════════════════════════

eval_wandb_cfg = WandbConfig(
    enabled=True,
    project="mmarl-disturb-with-obs",
    group="eval",
    tags=["eval", "disturbance", "observation"],
    sync_tensorboard=True,
)

# ════════════════════════════════════════════════════════════════
# Checkpoint 配置
# ════════════════════════════════════════════════════════════════

checkpoint_cfg = CheckpointConfig(
    # 方式1：从训练实验名自动查找（推荐）
    # 自动查找 {experiment_dir}/../251216_baseline99/results/{latest_run_group}/train/models/
    from_experiment="251216_baseline99",
    # 方式2：显式指定路径（备选）
    # path="/path/to/models",
    # 方式3：相对路径（备选，相对于当前 experiment 的 results 目录）
    # relative_path="251217/1530/42-158-pettingzoo_mw/train/models",
)

# ════════════════════════════════════════════════════════════════
# 训练实验配置
# ════════════════════════════════════════════════════════════════

train_experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=DisturbWithObsTrainEnvConfig(),
    algo_id=AlgoId.MAPPO,
    algo_cfg=DisturbWithObsTrainAlgoConfig(),
    wandb=train_wandb_cfg,
)

# ════════════════════════════════════════════════════════════════
# 评估实验配置
# ════════════════════════════════════════════════════════════════

eval_experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=DisturbWithObsEvalEnvConfig(),
    algo_id=AlgoId.MAPPO,
    algo_cfg=DisturbWithObsEvalAlgoConfig(),
    wandb=eval_wandb_cfg,
)
