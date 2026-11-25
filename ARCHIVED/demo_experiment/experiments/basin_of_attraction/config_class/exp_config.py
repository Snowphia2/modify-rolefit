"""
吸引域测试实验配置

评估 MultiWalker policy 在不同上坡角度和坡长参数下的成功率。
"""

from dataclasses import dataclass, field

from mmarl.framework.core import (
    EnvId,
    AlgoId,
    ExperimentConfig,
)
from mmarl.framework.core.algo_configs import BaseMAPPOAlgoConfig
from mmarl.framework.core.configs import (
    SeedConfig,
    DeviceConfig,
    TrainConfig,
    EvalConfig,
    WandbConfig,
    CheckpointConfig,
)
from mmarl.framework.core.env.playbooks import PlaybookSpec
from mmarl.framework.core.env.metrics import MetricSpec
from mmarl.framework.core.env.summaries import SummarySpec
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig

# 从实验目录的 overrides 导入自定义组件
from ..overrides import (
    BasinOfAttractionParams,
    EpisodeSuccessParams,
    BasinOfAttractionMetricParams,
    TerrainRewardSummary,
    TerrainRewardSummaryParams,
)


class BasinOfAttractionEnvConfig(MultiWalkerEnvConfig):
    """
    吸引域测试环境配置

    配置参数扫描范围：
    - 角度：5-50 度，步长 3（共 16 个角度）
    - 坡长：10, 13, 16, 19, 22（共 5 个坡长）
    - 总组合数：16 × 5 = 80 个参数组合
    """

    def __init__(self):
        super().__init__()
        # 基础配置
        self.n_walkers = 3
        self.max_cycles = 500
        self.terrain_length = 200

        # 使用 eval_playbook_specs（只在 eval 时生效）
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="basin_test",
                impl_id="custom.basin_of_attraction.basin_test",
                params=BasinOfAttractionParams(
                    angles=list(range(10, 51, 1)),  # 10-51 步长1
                    slope_lengths=list(range(5, 10, 5)),  # 实际上只测5
                    flat_before=50,  # 上坡前50步平地
                    flat_after=100,  # 上坡后100步平地
                ),
            ),
        ]

        # Metrics：成功判断和吸引域统计
        self.metric_cfgs = [
            MetricSpec(
                name="episode_success",
                impl_id="custom.basin_of_attraction.episode_success",
                params=EpisodeSuccessParams(),
            ),
            MetricSpec(
                name="basin_of_attraction",
                impl_id="custom.basin_of_attraction.basin_of_attraction",
                params=BasinOfAttractionMetricParams(),
            ),
        ]

        # Summaries：eval 完成后生成报告
        self.summary_specs = [
            SummarySpec(
                name="terrain_reward",
                impl_cls=TerrainRewardSummary,
                params=TerrainRewardSummaryParams(),
            ),
        ]


@dataclass
class BasinOfAttractionAlgoConfig(BaseMAPPOAlgoConfig):
    """
    吸引域测试算法配置
    """

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=0))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            n_rollout_threads=1,
            num_env_steps=10000000,
        )
    )
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            n_eval_rollout_threads=20,  # 10个并行环境，每个episode测试10个参数组合
            eval_episodes=20,  # 8个episodes，总共80次测试，正好覆盖80个组合
        )
    )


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

# ════════════════════════════════════════════════════════════════
# 创建实验配置实例
# ════════════════════════════════════════════════════════════════

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 训练配置（向后兼容，支持旧的 Entrypoint.py）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=BasinOfAttractionEnvConfig(),
    algo_id=AlgoId.MAPPO,
    algo_cfg=BasinOfAttractionAlgoConfig(),
    wandb=wandb_cfg,
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 训练专用配置（train.py 使用）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
train_experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=MultiWalkerEnvConfig(
        n_walkers=3,
        max_cycles=500,
        terrain_length=200,
    ),
    algo_id=AlgoId.MAPPO,
    algo_cfg=BasinOfAttractionAlgoConfig(),
    wandb=WandbConfig(
        enabled=True,
        project="mmarl-basin-train",
        group="demo",
        tags=["basin_train"],
        sync_tensorboard=True,
    ),
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 评估专用配置（eval.py 使用）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
eval_experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=BasinOfAttractionEnvConfig(),  # 使用吸引域测试配置
    algo_id=AlgoId.MAPPO,
    algo_cfg=BasinOfAttractionAlgoConfig(),
    wandb=WandbConfig(
        enabled=True,
        project="mmarl-basin-of-attraction",
        group="demo",
        tags=["basin_eval"],
        sync_tensorboard=True,
    ),
)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Checkpoint 配置（eval.py 使用）
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
checkpoint_cfg = CheckpointConfig(
    # ✅ 方式1：从训练实验名自动查找（推荐）
    from_experiment="sweep_250723_mappo",
    seed=1,  # 可选：指定 seed，None 则选择第一个
    # 方式2：显式路径（备选）
    # path="/path/to/models",
    # 方式3：相对路径（备选）
    # relative_path="pettingzoo_mw/multiwalker/mappo/sweep_250723_mappo/seed-00001-.../models",
)
