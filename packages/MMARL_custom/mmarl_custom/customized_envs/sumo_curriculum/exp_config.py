"""
SUMO Curriculum 默认配置

实现 30M 步的课程学习策略：
- 阶段 1 (0-10M)：无扰动 - 稳态学习
- 阶段 2 (10M-15M)：Small Surge - 每次注入 20-40 辆车
- 阶段 3 (15M-20M)：Large Surge - 每次注入 60-100 辆车
- 阶段 4-7 (20M-30M)：LaneClose 轮换（4 条 lane）
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar

from mmarl.framework.core.configs.algo_configs import (
    BaseMAPPOAlgoConfig,
    PPOParamConfig,
    MultiAlgoEvalConfig,
)
from mmarl.framework.core.configs.configs import (
    SeedConfig,
    DeviceConfig,
    TrainConfig,
    EvalConfig,
    WandbConfig,
    CheckpointConfig,
    ExperimentConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core import EnvId, AlgoId
from mmarl.framework.envs.sumo.mmarl import SumoEnvConfig
from mmarl.framework.core.env.components.transient import (
    TransientDetectorConfig,
    PhaseAdaptiveRewardConfig,
)
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core.env.plugins.core.metrics import (
    MetricSpec,
    RankGroup,
    RankGroupedMetricParams,
)

# 导入 Playbook 参数（从 sumo_transient）
from mmarl_custom.customized_envs.sumo_transient.overrides import (
    SumoCurriculumParams,
    SumoStageParams,
    SumoEventType,
    SumoGridParams,
    DisturbanceWindow,
)


# ════════════════════════════════════════════════════════════════
# 暂态框架配置（SUMO 专用参数）
# ════════════════════════════════════════════════════════════════


def get_sumo_detector_config() -> TransientDetectorConfig:
    """
    获取 SUMO 专用的暂态判定器配置

    参数设计（参考计划文档）：
    - window_size=10: 对应 5 分钟历史（1 step = 30 秒）
    - delta_steady=5.0 s/step: 等待时间变化率阈值（稳态）
    - delta_collapse=30.0 s/step: 等待时间快速上升阈值（崩溃）
    - jerk_threshold=2.0 s/step²: 加速度变化率阈值
    - safe_range=(0, 300) s: 等待时间安全范围（0-300 秒）
    """
    return TransientDetectorConfig(
        window_size=10,  # 对应 5 分钟历史（30s * 10 = 300s）
        delta_steady=5.0,  # s/step（等待时间变化率阈值）
        delta_collapse=30.0,  # s/step（等待时间快速上升阈值）
        jerk_threshold=2.0,  # s/step²（加速度变化率阈值）
        safe_range=(0.0, 300.0),  # s（等待时间安全范围）
    )


def get_sumo_reward_config() -> PhaseAdaptiveRewardConfig:
    """
    获取 SUMO 专用的奖励整形器配置

    参数设计：
    - 稳态期：重点惩罚等待时间的方差，追求平稳
    - 暂态期：重点奖励等待时间下降趋势（队列消散）
    - 归一化因子针对秒级单位调整（等待时间范围 0-300s）
    """
    return PhaseAdaptiveRewardConfig(
        # 稳态期参数
        steady_velocity_weight=0.4,  # 惩罚等待时间变化速度
        steady_variance_weight=0.4,  # 惩罚等待时间方差
        # 暂态期参数
        transient_trend_weight=0.6,  # 重点奖励下降趋势
        # 崩溃惩罚
        collapse_penalty=-100.0,
        # 归一化参数（针对秒级单位，等待时间范围 0-300s）
        velocity_scale=10.0,  # s/step（等待时间变化率归一化）
        variance_scale=100.0,  # s²（等待时间方差归一化）
        trend_scale=10.0,  # s²/step（趋势项归一化）
        # 总体缩放（叠加到原有 reward 上）
        global_scale=0.5,
    )


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoCurriculumEnvConfig(SumoEnvConfig):
    """
    SUMO 课程学习环境配置

    继承 SumoEnvConfig，添加暂态框架配置。
    强制设置 reward_fn="pressure" 和 delta_time=30。

    课程学习策略（30M 步）：
    - 阶段 1 (0-10M)：无扰动 - 稳态学习
    - 阶段 2 (10M-15M)：Small Surge - 每次注入 20-40 辆车
    - 阶段 3 (15M-20M)：Large Surge - 每次注入 60-100 辆车
    - 阶段 4 (20M-22.5M)：LaneClose A0B0_1
    - 阶段 5 (22.5M-25M)：LaneClose A1B1_1
    - 阶段 6 (25M-27.5M)：LaneClose A2B2_1
    - 阶段 7 (27.5M-30M)：LaneClose A3B3_1
    """

    # ════════════════════════════════════════════════════════════════
    # SUMO 必须参数（根据计划强制设置）
    # ════════════════════════════════════════════════════════════════
    reward_fn: str = "pressure"  # 强制使用 pressure 奖励
    delta_time: int = 30  # 强制设置 30 秒时间粒度

    # ════════════════════════════════════════════════════════════════
    # 暂态框架配置
    # ════════════════════════════════════════════════════════════════
    transient_detector_config: TransientDetectorConfig = field(
        default_factory=get_sumo_detector_config
    )
    transient_reward_config: PhaseAdaptiveRewardConfig = field(
        default_factory=get_sumo_reward_config
    )

    # 是否启用暂态奖励叠加
    transient_reward_enabled: bool = True

    # 是否扩展观测空间（添加等待时间、导数和阶段信息）
    extended_obs_enabled: bool = True

    def __post_init__(self) -> None:
        """初始化后处理：设置课程学习 Playbook 和默认 Metrics"""
        # 调用父类 __post_init__ 以计算 max_cycles
        super().__post_init__()

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用默认 Metrics
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = self.get_default_metric_specs()

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：使用课程学习 Playbook
        #
        # 课程学习策略（2M 步）：
        # - 阶段 1 (0-600k)：无扰动 - 稳态学习
        # - 阶段 2 (600k-950k)：Small Surge - 每次注入 20-40 辆车
        # - 阶段 3 (950k-1.3M)：Large Surge - 每次注入 60-100 辆车
        # - 阶段 4-7 (1.3M-2M)：LaneClose 轮换（4 条 lane）
        #
        # 扰动控制逻辑：
        # - min_trigger_step=30: episode 中最早触发步数（episode 通常 100-200 步）
        # - disturbance_duration=60: 扰动持续 60 步（确保在 episode 结束前恢复）
        # - trigger_prob=0.004: 每步触发概率（1000 步内约 1-2 次）
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="sumo_curriculum",
                impl_id="custom.sumo.curriculum",
                params=SumoCurriculumParams(
                    stages=[
                        # 阶段 2：Small Surge (600k-950k)
                        SumoStageParams(
                            start_step=600_000,
                            end_step=950_000,
                            event_type=SumoEventType.TRAFFIC_SURGE,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                            surge_num_vehicles_min=20,
                            surge_num_vehicles_max=40,
                        ),
                        # 阶段 3：Large Surge (950k-1.3M)
                        SumoStageParams(
                            start_step=950_000,
                            end_step=1_300_000,
                            event_type=SumoEventType.TRAFFIC_SURGE,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                            surge_num_vehicles_min=60,
                            surge_num_vehicles_max=100,
                        ),
                        # 阶段 4：LaneClose A0B0_1 (1.3M-1.475M)
                        SumoStageParams(
                            start_step=1_300_000,
                            end_step=1_475_000,
                            event_type=SumoEventType.LANE_CLOSE,
                            trigger_prob=0.004,
                            lane_id="A0B0_1",
                        ),
                        # 阶段 5：LaneClose A1B1_1 (1.475M-1.65M)
                        SumoStageParams(
                            start_step=1_475_000,
                            end_step=1_650_000,
                            event_type=SumoEventType.LANE_CLOSE,
                            trigger_prob=0.004,
                            lane_id="A1B1_1",
                        ),
                        # 阶段 6：LaneClose A2B2_1 (1.65M-1.825M)
                        SumoStageParams(
                            start_step=1_650_000,
                            end_step=1_825_000,
                            event_type=SumoEventType.LANE_CLOSE,
                            trigger_prob=0.004,
                            lane_id="A2B2_1",
                        ),
                        # 阶段 7：LaneClose A3B3_1 (1.825M-2M)
                        SumoStageParams(
                            start_step=1_825_000,
                            end_step=2_000_000,
                            event_type=SumoEventType.LANE_CLOSE,
                            trigger_prob=0.004,
                            lane_id="A3B3_1",
                        ),
                    ],
                    min_trigger_step=30,  # episode 中最早触发步数
                    disturbance_duration=60,  # 扰动持续 60 步
                    # 全局默认值（当 stage 未指定时使用）
                    surge_num_vehicles_min=20,
                    surge_num_vehicles_max=100,
                    lane_id="A2B2_1",
                ),
            ),
        ]

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        添加暂态框架配置到 env_args。
        """
        env_args = super().to_harl_env_args()

        # 添加暂态框架配置（由 Override 的 Interface 读取）
        env_args["_mmarl_transient"] = {
            "detector_config": self.transient_detector_config,
            "reward_config": self.transient_reward_config,
            "reward_enabled": self.transient_reward_enabled,
            "extended_obs_enabled": self.extended_obs_enabled,
        }

        return env_args


# ════════════════════════════════════════════════════════════════
# 环境配置：评估用
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoCurriculumEvalEnvConfig(SumoCurriculumEnvConfig):
    """
    SUMO Curriculum Eval 环境配置

    特性：
    - max_cycles = 2000（双窗口扰动需要更长 episode，对应约 1000 分钟）
    - 使用分 rank 的 Surge + LaneClose 网格测试 Playbook
    """

    def __post_init__(self) -> None:
        """初始化后处理：覆盖父类配置并设置 Eval Metrics"""
        # 设置 num_seconds（必须在调用 super().__post_init__() 之前设置）
        # 这样父类才能正确计算 max_cycles
        # max_cycles = (num_seconds // delta_time) - 1
        # 对于 2000 步（双窗口扰动需要更长 episode）：
        # num_seconds = (2000 + 1) * 30 = 60030 秒 ≈ 1000 分钟
        self.num_seconds = 60030  # 对应 max_cycles = 2000

        # 调用父类 __post_init__ 以确保基础配置正确（计算 max_cycles）
        super().__post_init__()

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用分组 Metrics
        # ════════════════════════════════════════════════════════════════
        # 定义分组配置（small, large, outage）
        rank_groups = [
            RankGroup(name="small", ranks=[0, 1]),
            RankGroup(name="large", ranks=[2, 3, 4]),
            RankGroup(name="outage", ranks=[5, 6, 7, 8]),
        ]
        grouped_params = RankGroupedMetricParams(
            groups=rank_groups,
            include_overall=True,  # 同时输出总体统计
        )

        # 为所有 metric 配置分组版本
        self.metric_cfgs = [
            MetricSpec(
                name="waiting_time",
                impl_id="sumo.waiting_time",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="queue_length",
                impl_id="sumo.queue_length",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="average_speed",
                impl_id="sumo.average_speed",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="system_total_waiting_time",
                impl_id="sumo.system_total_waiting_time",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="waiting_time_ts",
                impl_id="sumo.waiting_time_ts",
            ),
            MetricSpec(
                name="queued_vehicles_ts",
                impl_id="sumo.queued_vehicles_ts",
            ),
            MetricSpec(
                name="queue_growth_rate_ts",
                impl_id="sumo.queue_growth_rate_ts",
            ),
            MetricSpec(
                name="system_total_waiting_time_ts",
                impl_id="sumo.system_total_waiting_time_ts",
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # 设置 Eval Playbook：Surge + LaneClose 网格测试
        #
        # 参数网格设计（对应训练阶段的课程学习）：
        # - 5 个流量激增强度（20-100 等步长，覆盖 Small Surge 20-40 和 Large Surge 60-100）
        # - 4 个车道关闭（A0B0_1, A1B1_1, A2B2_1, A3B3_1，对应训练阶段 4-7）
        # - 双窗口扰动（200-700, 1200-1700，适配 max_cycles=2000）
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="sumo_grid",
                impl_id="custom.sumo.grid",
                params=SumoGridParams(
                    num_surge_groups=5,
                    surge_min=20,  # 对应训练阶段 Small Surge 最小值
                    surge_max=100,  # 对应训练阶段 Large Surge 最大值
                    lane_ids=[
                        "A0B0_1",
                        "A1B1_1",
                        "A2B2_1",
                        "A3B3_1",
                    ],  # 对应训练阶段 4-7
                    windows=[
                        DisturbanceWindow(trigger_step=200, restore_step=700),
                        DisturbanceWindow(trigger_step=1200, restore_step=1700),
                    ],
                ),
            ),
        ]


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoCurriculumAlgoConfig(BaseMAPPOAlgoConfig):
    """
    SUMO Curriculum 算法配置

    继承 BaseMAPPOAlgoConfig，设置适合交通信号控制的超参数。
    """

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            share_param=True,
            fixed_order=True,
            ppo_epoch=5,
            actor_num_mini_batch=2,
        )
    )


@dataclass
class SumoCurriculumTrainAlgoConfig(SumoCurriculumAlgoConfig):
    """训练算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(num_env_steps=2_000_000)
    )


@dataclass
class SumoCurriculumEvalAlgoConfig(SumoCurriculumAlgoConfig):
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
            n_eval_rollout_threads=8,
            eval_episodes=8,
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoCurriculumConfig(HydraRunConfig):
    """
    SUMO Curriculum 默认配置类（嵌套结构）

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
    env_cfg: SumoCurriculumEnvConfig = field(default_factory=SumoCurriculumEnvConfig)
    eval_env_cfg: SumoCurriculumEvalEnvConfig = field(
        default_factory=SumoCurriculumEvalEnvConfig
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
            group="baseline",
            tags=["curriculum", "sumo"],
            sync_tensorboard=True,
        )
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            from_experiment=None,
            path=None,
        )
    )

    # ════════════════════════════════════════════════════════════════
    # 多算法 Eval 配置（支持命令行切换算法）
    # ════════════════════════════════════════════════════════════════
    multi_algo_eval: MultiAlgoEvalConfig = field(default_factory=MultiAlgoEvalConfig)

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
            effective_algo_id = getattr(algo_cfg, "algo_id", None) or self._algo_id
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
            wandb=self.wandb,
            run_group=getattr(self, "run_group", None) or RunGroupConfig(),
        )
