"""
SUMO Multi-Scale 默认配置

支持 2x2、3x3、4x4 三种场景规模，通过 SumoSceneScale 枚举自动配置：
- net_file / route_file：场景文件路径
- lane_ids：可用于 LaneClose 事件的车道列表
- surge_min / surge_max：适合该规模的流量激增范围

设计理念：
- 统一的 CustomizedEnv，避免代码重复
- 场景参数自动适配，扰动强度随规模调整
- 支持命令行动态切换场景
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar
from enum import Enum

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
# 场景规模枚举和配置
# ════════════════════════════════════════════════════════════════


class SumoSceneScale(Enum):
    """SUMO 场景规模枚举"""

    SMALL_2x2 = "2x2"  # 4 节点
    MEDIUM_3x3 = "3x3"  # 9 节点
    LARGE_4x4 = "4x4"  # 16 节点


@dataclass
class ScaleSpecificConfig:
    """
    场景特定配置

    :param net_file: SUMO 路网文件路径
    :param route_file: SUMO 路由文件路径
    :param num_agents: 智能体（交通信号灯）数量
    :param lane_ids: 可用于 LaneClose 事件的车道 ID 列表
    :param surge_min: 该规模下合适的最小 surge 车辆数
    :param surge_max: 该规模下合适的最大 surge 车辆数
    """

    net_file: str
    route_file: str
    num_agents: int
    lane_ids: list[str]
    surge_min: int
    surge_max: int


# ════════════════════════════════════════════════════════════════
# 场景配置注册表
# ════════════════════════════════════════════════════════════════

SCALE_REGISTRY: dict[SumoSceneScale, ScaleSpecificConfig] = {
    # ────────────────────────────────────────────────────────────
    # 2x2 Grid：4 个节点
    # ────────────────────────────────────────────────────────────
    # Junction IDs: 1, 2, 5, 6
    # Lane 命名规则: h{row}{col}_{lane_idx}, v{row}{col}_{lane_idx}
    #   - h: 水平方向, v: 垂直方向
    #   - row/col: 行列位置（1-based）
    #   - lane_idx: 车道索引（0-based）
    # 选择策略：选择连接不同节点的主干道
    SumoSceneScale.SMALL_2x2: ScaleSpecificConfig(
        net_file="packages/SUMO/sumo_rl/nets/2x2grid/2x2.net.xml",
        route_file="packages/SUMO/sumo_rl/nets/2x2grid/2x2.rou.xml",
        num_agents=4,
        lane_ids=[
            "h12_0",  # 连接节点 1-2 的水平车道
            "v12_0",  # 连接节点 1-5 的垂直车道
            "h22_0",  # 连接节点 5-6 的水平车道
            "v22_0",  # 连接节点 2-6 的垂直车道
        ],
        surge_min=10,  # 小场景：10-30 辆
        surge_max=30,
    ),
    # ────────────────────────────────────────────────────────────
    # 3x3 Grid：9 个节点
    # ────────────────────────────────────────────────────────────
    # Junction IDs: 0, 1, 2, 3, 4, 5, 6, 7, 8
    # Lane 命名规则: {junction_id}{direction}i_{lane_idx}
    #   - junction_id: 节点 ID（0-8）
    #   - direction: E(东), W(西), N(北), S(南)
    #   - i/o: incoming/outgoing
    #   - lane_idx: 车道索引（0-based）
    # 选择策略：选择中心节点(4)和边缘节点(0,2,6,8)的主干道
    SumoSceneScale.MEDIUM_3x3: ScaleSpecificConfig(
        net_file="packages/SUMO/sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml",
        route_file="packages/SUMO/sumo_rl/nets/3x3grid/routes14000.rou.xml",
        num_agents=9,
        lane_ids=[
            "0Ei_0",  # 节点 0（左上）东向进入
            "1Wi_0",  # 节点 1（上中）西向进入
            "2Ei_0",  # 节点 2（右上）东向进入
            "3Ni_0",  # 节点 3（左中）北向进入
            "4Si_0",  # 节点 4（中心）南向进入
            "5Ni_0",  # 节点 5（右中）北向进入
            "6Ei_0",  # 节点 6（左下）东向进入
            "7Wi_0",  # 节点 7（下中）西向进入
            "8Ei_0",  # 节点 8（右下）东向进入
        ],
        # ------------------------------------------------------------------
        # 为了制造可观察的相变（稳态→暂态→崩溃），把 3x3 的扰动强度拉到
        # 策略阈值以上：60 → 180。当前模型对 60 辆 surge 几乎无感，180 辆能
        # 在单个入口瓶颈累积真实队列。
        # ------------------------------------------------------------------
        surge_min=50,  # 中场景：50-180 辆（加强版）
        surge_max=180,
    ),
    # ────────────────────────────────────────────────────────────
    # 4x4 Grid：16 个节点
    # ────────────────────────────────────────────────────────────
    # Junction IDs: A0-A3, B0-B3, C0-C3, D0-D3
    # Lane 命名规则: {from_junction}{to_junction}_{lane_idx}
    #   - from_junction, to_junction: 连接的节点名（如 A0, B0）
    #   - lane_idx: 车道索引（0-based）
    # 选择策略：选择 4x4 网格中的主干道（sumo_curriculum 使用的 lane_ids）
    SumoSceneScale.LARGE_4x4: ScaleSpecificConfig(
        net_file="packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml",
        route_file="packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4_1.rou.xml",
        num_agents=16,
        lane_ids=[
            "A0B0_1",  # 第 1 行主干道
            "A1B1_1",  # 第 2 行主干道
            "A2B2_1",  # 第 3 行主干道
            "A3B3_1",  # 第 4 行主干道
        ],
        surge_min=40,  # 大场景：40-120 辆
        surge_max=120,
    ),
}


# ════════════════════════════════════════════════════════════════
# 暂态框架配置（SUMO 专用参数）
# ════════════════════════════════════════════════════════════════


def get_sumo_detector_config() -> TransientDetectorConfig:
    """
    获取 SUMO 专用的暂态判定器配置

    参数设计（参考 sumo_curriculum）：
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
class SumoMultiScaleEnvConfig(SumoEnvConfig):
    """
    SUMO Multi-Scale 环境配置

    支持通过 scale 枚举自动配置不同规模场景。
    强制设置 reward_fn="pressure" 和 delta_time=30。

    场景规模：
    - SMALL_2x2: 4 节点（2x2grid）
    - MEDIUM_3x3: 9 节点（3x3grid）
    - LARGE_4x4: 16 节点（grid4x4，默认）
    """

    # ════════════════════════════════════════════════════════════════
    # 场景规模选择
    # ════════════════════════════════════════════════════════════════
    scale: SumoSceneScale = SumoSceneScale.LARGE_4x4  # 默认 4x4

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
        """初始化后处理：根据 scale 自动配置场景文件和 Playbook"""
        # ════════════════════════════════════════════════════════════════
        # 1. 根据 scale 从注册表获取配置
        # ════════════════════════════════════════════════════════════════
        scale_cfg = SCALE_REGISTRY[self.scale]

        # ════════════════════════════════════════════════════════════════
        # 2. 自动设置场景文件
        # ════════════════════════════════════════════════════════════════
        self.net_file = scale_cfg.net_file
        self.route_file = scale_cfg.route_file

        # ════════════════════════════════════════════════════════════════
        # 3. 调用父类 __post_init__ 以计算 max_cycles
        # ════════════════════════════════════════════════════════════════
        super().__post_init__()

        # ════════════════════════════════════════════════════════════════
        # 4. Metrics 配置：使用默认 Metrics
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = self.get_default_metric_specs()

        # ════════════════════════════════════════════════════════════════
        # 5. Playbook 配置：根据场景规模构建课程学习 Playbook
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = self._build_curriculum_playbook(scale_cfg)

    def _build_curriculum_playbook(
        self, scale_cfg: ScaleSpecificConfig
    ) -> list[PlaybookSpec]:
        """
        根据场景规模构建课程学习 Playbook

        课程学习策略（2M 步）：
        - 阶段 1 (0-600k)：无扰动 - 稳态学习
        - 阶段 2 (600k-950k)：Small Surge - 使用 surge_min
        - 阶段 3 (950k-1.3M)：Large Surge - 使用 surge_max
        - 阶段 4+ (1.3M-2M)：LaneClose 轮换（根据 lane_ids 数量动态分配）

        :param scale_cfg: 场景特定配置
        :return: PlaybookSpec 列表
        """
        stages = []

        # ────────────────────────────────────────────────────────────
        # 阶段 2：Small Surge (600k-950k)
        # ────────────────────────────────────────────────────────────
        stages.append(
            SumoStageParams(
                start_step=600_000,
                end_step=950_000,
                event_type=SumoEventType.TRAFFIC_SURGE,
                trigger_prob=0.004,  # 1000 步内约 1-2 次
                surge_num_vehicles_min=scale_cfg.surge_min,
                surge_num_vehicles_max=scale_cfg.surge_min
                + (scale_cfg.surge_max - scale_cfg.surge_min) // 2,
            )
        )

        # ────────────────────────────────────────────────────────────
        # 阶段 3：Large Surge (950k-1.3M)
        # ────────────────────────────────────────────────────────────
        stages.append(
            SumoStageParams(
                start_step=950_000,
                end_step=1_300_000,
                event_type=SumoEventType.TRAFFIC_SURGE,
                trigger_prob=0.004,  # 1000 步内约 1-2 次
                surge_num_vehicles_min=scale_cfg.surge_min
                + (scale_cfg.surge_max - scale_cfg.surge_min) // 2,
                surge_num_vehicles_max=scale_cfg.surge_max,
            )
        )

        # ────────────────────────────────────────────────────────────
        # 阶段 4+：LaneClose 轮换（1.3M-2M，根据 lane_ids 数量分配）
        # ────────────────────────────────────────────────────────────
        num_lanes = len(scale_cfg.lane_ids)
        lane_stage_duration = (
            2_000_000 - 1_300_000
        ) // num_lanes  # 每个 lane 的阶段时长

        for i, lane_id in enumerate(scale_cfg.lane_ids):
            start_step = 1_300_000 + i * lane_stage_duration
            end_step = (
                1_300_000 + (i + 1) * lane_stage_duration
                if i < num_lanes - 1
                else 2_000_000
            )

            stages.append(
                SumoStageParams(
                    start_step=start_step,
                    end_step=end_step,
                    event_type=SumoEventType.LANE_CLOSE,
                    trigger_prob=0.004,
                    lane_id=lane_id,
                )
            )

        # ────────────────────────────────────────────────────────────
        # 返回 Playbook 配置
        # ────────────────────────────────────────────────────────────
        return [
            PlaybookSpec(
                name="sumo_curriculum",
                impl_id="custom.sumo.curriculum",
                params=SumoCurriculumParams(
                    stages=stages,
                    min_trigger_step=30,  # episode 中最早触发步数
                    disturbance_duration=60,  # 扰动持续 60 步
                    # 全局默认值（当 stage 未指定时使用）
                    surge_num_vehicles_min=scale_cfg.surge_min,
                    surge_num_vehicles_max=scale_cfg.surge_max,
                    lane_id=scale_cfg.lane_ids[0],  # 默认使用第一个 lane
                ),
            )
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
class SumoMultiScaleEvalEnvConfig(SumoMultiScaleEnvConfig):
    """
    SUMO Multi-Scale Eval 环境配置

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
        # 获取场景特定配置（用于构建 Eval Playbook）
        # ════════════════════════════════════════════════════════════════
        scale_cfg = SCALE_REGISTRY[self.scale]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用分组 Metrics
        # ════════════════════════════════════════════════════════════════
        # 定义分组配置（small, large, outage）
        # 根据场景规模调整分组（不同规模的 rank 数量不同）
        rank_groups = [
            RankGroup(name="small", ranks=[0, 1]),
            RankGroup(name="large", ranks=list(range(2, min(5, scale_cfg.num_agents)))),
            RankGroup(
                name="outage", ranks=list(range(5, min(9, scale_cfg.num_agents)))
            ),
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
        # - 5 个流量激增强度（根据 surge_min 和 surge_max 均匀分布）
        # - N 个车道关闭（根据 scale_cfg.lane_ids，动态适配场景规模）
        # - 双窗口扰动（200-700, 1200-1700，适配 max_cycles=2000）
        # ════════════════════════════════════════════════════════════════
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="sumo_grid",
                impl_id="custom.sumo.grid",
                params=SumoGridParams(
                    num_surge_groups=5,
                    surge_min=scale_cfg.surge_min,  # 根据场景规模调整
                    surge_max=scale_cfg.surge_max,  # 根据场景规模调整
                    lane_ids=scale_cfg.lane_ids,  # 根据场景规模调整
                    windows=[
                        # 两个长窗口（1200 步），给系统时间完整走过稳态→暂态→崩溃。
                        # 第二窗口 restore_step=1999 贴着 max_cycles=2000 收尾，
                        # 确保扰动阶段在 episode 内完整发生。
                        DisturbanceWindow(trigger_step=150, restore_step=1350),
                        DisturbanceWindow(trigger_step=1450, restore_step=1999),
                    ],
                ),
            )
        ]


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class SumoMultiScaleAlgoConfig(BaseMAPPOAlgoConfig):
    """
    SUMO Multi-Scale 算法配置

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
class SumoMultiScaleTrainAlgoConfig(SumoMultiScaleAlgoConfig):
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
class SumoMultiScaleEvalAlgoConfig(SumoMultiScaleAlgoConfig):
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
class SumoMultiScaleConfig(HydraRunConfig):
    """
    SUMO Multi-Scale 默认配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = SumoMultiScaleTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = SumoMultiScaleEvalAlgoConfig
    _env_id: ClassVar = EnvId.SUMO
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值（嵌套结构）
    # ════════════════════════════════════════════════════════════════
    env_cfg: SumoMultiScaleEnvConfig = field(default_factory=SumoMultiScaleEnvConfig)
    eval_env_cfg: SumoMultiScaleEvalEnvConfig = field(
        default_factory=SumoMultiScaleEvalEnvConfig
    )
    train_algo_cfg: SumoMultiScaleTrainAlgoConfig = field(
        default_factory=SumoMultiScaleTrainAlgoConfig
    )
    eval_algo_cfg: SumoMultiScaleEvalAlgoConfig = field(
        default_factory=SumoMultiScaleEvalAlgoConfig
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-multi-scale",
            group="baseline",
            tags=["multi-scale", "sumo"],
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
