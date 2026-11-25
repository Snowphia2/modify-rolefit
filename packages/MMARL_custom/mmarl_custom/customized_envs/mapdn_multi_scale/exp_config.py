"""
MAPDN Multi-Scale 默认配置

支持 case33、case141、case322 三种场景规模，通过 MapdnSceneScale 枚举自动配置：
- scenario：场景名称
- action_scale / action_bias：动作空间参数
- num_agents：智能体数量（用于动态生成 Outage 阶段）

设计理念：
- 统一的 CustomizedEnv，避免代码重复
- 场景参数自动适配，课程学习根据智能体数量动态调整
- 支持命令行动态切换场景
- 完全复用 mapdn_transient_curriculum 的 Override 配置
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
from mmarl.framework.envs.mapdn.mmarl import MapdnEnvConfig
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
from mmarl.framework.core import EnvId, AlgoId

# 导入 Playbook 参数（从 mapdn_transient_curriculum）
from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides import (
    MapdnCurriculumParams,
    MapdnStageParams,
    MapdnEventType,
    MapdnGridParams,
    DisturbanceWindow,
)

# 导入基础配置（从 mapdn_transient）
from mmarl_custom.customized_envs.mapdn_transient.exp_config import (
    get_mapdn_detector_config,
    get_mapdn_reward_config,
)


# ════════════════════════════════════════════════════════════════
# 场景规模枚举和配置
# ════════════════════════════════════════════════════════════════


class MapdnSceneScale(Enum):
    """MAPDN 场景规模枚举"""

    SMALL_33 = "case33"  # 33 节点，6 智能体
    MEDIUM_141 = "case141"  # 141 节点，22 智能体
    LARGE_322 = "case322"  # 322 节点，38 智能体


@dataclass
class ScaleSpecificConfig:
    """
    场景特定配置

    :param scenario: 场景名称（如 "case33_3min_final"）
    :param num_agents: 智能体数量
    :param action_scale: 动作缩放因子
    :param action_bias: 动作偏置
    """

    scenario: str
    num_agents: int
    action_scale: float
    action_bias: float


# ════════════════════════════════════════════════════════════════
# 场景配置注册表
# ════════════════════════════════════════════════════════════════

SCALE_REGISTRY: dict[MapdnSceneScale, ScaleSpecificConfig] = {
    # ────────────────────────────────────────────────────────────
    # case33：33 节点，6 智能体
    # ────────────────────────────────────────────────────────────
    MapdnSceneScale.SMALL_33: ScaleSpecificConfig(
        scenario="case33_3min_final",
        num_agents=6,
        action_scale=0.8,
        action_bias=0.0,
    ),
    # ────────────────────────────────────────────────────────────
    # case141：141 节点，22 智能体
    # ────────────────────────────────────────────────────────────
    MapdnSceneScale.MEDIUM_141: ScaleSpecificConfig(
        scenario="case141_3min_final",
        num_agents=22,
        action_scale=0.6,
        action_bias=0.0,
    ),
    # ────────────────────────────────────────────────────────────
    # case322：322 节点，38 智能体
    # ────────────────────────────────────────────────────────────
    MapdnSceneScale.LARGE_322: ScaleSpecificConfig(
        scenario="case322_3min_final",
        num_agents=38,
        action_scale=0.8,
        action_bias=0.0,
    ),
}


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnMultiScaleEnvConfig(MapdnEnvConfig):
    """
    MAPDN Multi-Scale 环境配置

    支持通过 scale 枚举自动配置不同规模场景。
    强制设置课程学习策略（LoadAdd + Outage）。

    场景规模：
    - SMALL_33: 33 节点，6 智能体（默认）
    - MEDIUM_141: 141 节点，22 智能体
    - LARGE_322: 322 节点，38 智能体
    """

    # ════════════════════════════════════════════════════════════════
    # 场景规模选择
    # ════════════════════════════════════════════════════════════════
    scale: MapdnSceneScale = MapdnSceneScale.SMALL_33  # 默认 case33

    # ════════════════════════════════════════════════════════════════
    # 暂态框架配置
    # ════════════════════════════════════════════════════════════════
    transient_detector_config: TransientDetectorConfig = field(
        default_factory=get_mapdn_detector_config
    )
    transient_reward_config: PhaseAdaptiveRewardConfig = field(
        default_factory=get_mapdn_reward_config
    )

    # 是否启用暂态奖励叠加
    transient_reward_enabled: bool = True

    # 是否扩展观测空间（添加导数和阶段信息 + outage one-hot）
    extended_obs_enabled: bool = True

    def __post_init__(self) -> None:
        """初始化后处理：根据 scale 自动配置场景文件和 Playbook"""
        # ════════════════════════════════════════════════════════════════
        # 1. 根据 scale 从注册表获取配置
        # ════════════════════════════════════════════════════════════════
        scale_cfg = SCALE_REGISTRY[self.scale]

        # ════════════════════════════════════════════════════════════════
        # 2. 自动设置场景参数
        # ════════════════════════════════════════════════════════════════
        self.scenario = scale_cfg.scenario
        self.action_scale = scale_cfg.action_scale
        self.action_bias = scale_cfg.action_bias

        # ════════════════════════════════════════════════════════════════
        # 3. 调用父类 __post_init__ 以处理 data_path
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

        课程学习策略（3.2M 步）：
        - 阶段 1（0-1M 步）：无扰动 - 稳态学习
        - 阶段 2（1M-1.5M 步）：Small LoadAdd - 减小负载（-1.0~0.0）
        - 阶段 3（1.5M-2M 步）：Large LoadAdd - 增加负载（0.0~1.0）
        - 阶段 4+（2M-3.2M 步）：Outage 轮换（根据 num_agents 数量动态分配）

        :param scale_cfg: 场景特定配置
        :return: PlaybookSpec 列表
        """
        stages = []

        # ────────────────────────────────────────────────────────────
        # 阶段 2：1M-1.5M 步，Small LoadAdd（-1.0~0.0，减小负载）
        # ────────────────────────────────────────────────────────────
        stages.append(
            MapdnStageParams(
                start_step=1_000_000,
                end_step=1_500_000,
                event_type=MapdnEventType.LOAD_ADD,
                trigger_prob=0.004,  # 1000 步内约 1-2 次
                add_value_min=-1.0,
                add_value_max=0.0,
            )
        )

        # ────────────────────────────────────────────────────────────
        # 阶段 3：1.5M-2M 步，Large LoadAdd（0.0~1.0，增加负载）
        # ────────────────────────────────────────────────────────────
        stages.append(
            MapdnStageParams(
                start_step=1_500_000,
                end_step=2_000_000,
                event_type=MapdnEventType.LOAD_ADD,
                trigger_prob=0.004,  # 1000 步内约 1-2 次
                add_value_min=0.0,
                add_value_max=1.0,
            )
        )

        # ────────────────────────────────────────────────────────────
        # 阶段 4+：Outage 轮换（2M-3.2M，根据 num_agents 数量动态分配）
        # ────────────────────────────────────────────────────────────
        num_agents = scale_cfg.num_agents
        outage_stage_duration = (
            3_200_000 - 2_000_000
        ) // num_agents  # 每个 agent 的阶段时长（1.2M 步分给所有 agent）

        for i in range(num_agents):
            start_step = 2_000_000 + i * outage_stage_duration
            end_step = (
                2_000_000 + (i + 1) * outage_stage_duration
                if i < num_agents - 1
                else 3_200_000
            )

            stages.append(
                MapdnStageParams(
                    start_step=start_step,
                    end_step=end_step,
                    event_type=MapdnEventType.OUTAGE,
                    trigger_prob=0.004,
                    outage_agent_idx=i,
                )
            )

        # ────────────────────────────────────────────────────────────
        # 返回 Playbook 配置
        # ────────────────────────────────────────────────────────────
        return [
            PlaybookSpec(
                name="mapdn_curriculum",
                impl_id="custom.mapdn.curriculum",
                params=MapdnCurriculumParams(
                    stages=stages,
                    min_trigger_step=50,  # episode 中最早触发步数（episode 共 240 步）
                    disturbance_duration=100,  # 扰动持续 100 步（确保在 episode 结束前恢复）
                    # 全局默认值（当 stage 未指定时使用）
                    add_value_min=-1.0,
                    add_value_max=1.0,
                    outage_reduction=0.8,  # 固定 80% 降额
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
class MapdnMultiScaleEvalEnvConfig(MapdnMultiScaleEnvConfig):
    """
    MAPDN Multi-Scale Eval 环境配置

    特性：
    - max_cycle = 240（MAPDN 标准配置）
    - 动态分组网格测试（根据场景规模调整）
    - 单窗口扰动：50~150
    """

    def __post_init__(self) -> None:
        """初始化后处理：覆盖父类配置并设置 Eval Playbook 和 Metrics"""
        # 调用父类 __post_init__ 以确保基础配置正确
        super().__post_init__()

        # 设置 max_cycles（MAPDN 标准配置）
        self.max_cycles = 240

        # ════════════════════════════════════════════════════════════════
        # 获取场景特定配置（用于构建 Eval Playbook）
        # ════════════════════════════════════════════════════════════════
        scale_cfg = SCALE_REGISTRY[self.scale]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用分组 Metric 区分不同负载组和 outage 组
        #
        # 分组策略（根据场景规模动态调整）：
        # - small: ranks [0, 1, 2, 3, 4] → 负载值 0.0~0.44
        # - large: ranks [5, 6, 7, 8, 9] → 负载值 0.56~1.0
        # - outage: ranks [10, ...] → Agent 0-N outage（根据 num_agents 动态调整）
        # ════════════════════════════════════════════════════════════════
        default_metrics = self.get_default_metric_specs()

        # 定义分组配置
        num_load_groups = 10  # 10 个 LoadAdd 组
        outage_start_rank = num_load_groups
        outage_end_rank = outage_start_rank + scale_cfg.num_agents

        rank_groups = [
            RankGroup(name="small", ranks=[0, 1, 2, 3, 4]),
            RankGroup(name="large", ranks=[5, 6, 7, 8, 9]),
            RankGroup(
                name="outage",
                ranks=list(range(outage_start_rank, outage_end_rank)),
            ),
        ]
        grouped_params = RankGroupedMetricParams(
            groups=rank_groups,
            include_overall=True,  # 同时输出总体统计
        )

        # 需要分组的 Metric 列表
        metrics_to_group = {
            "voltage_deviation",
            "episode_voltage_deviation",
            "episode_reward",
            "episode_voltage_out_of_control",
            "episode_controllable_ratio",
        }

        # 过滤掉需要分组的 metric
        filtered_metrics = [
            m for m in default_metrics if m.name not in metrics_to_group
        ]

        # 添加分组版本的 metric
        grouped_metrics = [
            MetricSpec(
                name="voltage_deviation",
                impl_id="mapdn.voltage_deviation",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="episode_voltage_deviation",
                impl_id="mapdn.episode_voltage_deviation",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="episode_reward",
                impl_id="mapdn.episode_reward",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="episode_voltage_out_of_control",
                impl_id="mapdn.episode_voltage_out_of_control",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="episode_controllable_ratio",
                impl_id="mapdn.episode_controllable_ratio",
                grouped_params=grouped_params,
            ),
        ]

        self.metric_cfgs = [*filtered_metrics, *grouped_metrics]

        # ════════════════════════════════════════════════════════════════
        # 设置 Eval Playbook：混合网格测试（负载增加 + Agent Outage）
        #
        # 参数网格设计（根据场景规模动态调整）：
        # - 10 个负载增加组（0.0~1.0）
        # - N 个 Agent Outage 组（根据 num_agents，动态适配场景规模）
        # - 单窗口扰动（50-150，适配 max_cycles=240）
        # ════════════════════════════════════════════════════════════════
        outage_agent_indices = list(range(scale_cfg.num_agents))

        self.eval_playbook_specs = [
            PlaybookSpec(
                name="mapdn_grid",
                impl_id="custom.mapdn.mapdn_grid",
                params=MapdnGridParams(
                    num_load_groups=10,
                    add_value_min=0.0,
                    add_value_max=1.0,
                    outage_agent_indices=outage_agent_indices,  # 根据场景规模调整
                    outage_reduction=0.8,
                    windows=[DisturbanceWindow(trigger_step=50, restore_step=150)],
                ),
            )
        ]


# ════════════════════════════════════════════════════════════════
# 算法配置
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnMultiScaleAlgoConfig(BaseMAPPOAlgoConfig):
    """
    MAPDN Multi-Scale 算法配置

    继承 BaseMAPPOAlgoConfig，设置适合电压控制的超参数。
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
class MapdnMultiScaleTrainAlgoConfig(MapdnMultiScaleAlgoConfig):
    """训练算法配置"""

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=1))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(num_env_steps=3_200_000)
    )  # 3.2M 步（对应课程学习阶段）


@dataclass
class MapdnMultiScaleEvalAlgoConfig(MapdnMultiScaleAlgoConfig):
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
            n_eval_rollout_threads=16,  # 默认 16（10 load + 6 outage），实际会根据场景调整
            eval_episodes=16,
        )
    )


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnMultiScaleConfig(HydraRunConfig):
    """
    MAPDN Multi-Scale 默认配置类（嵌套结构）

    使用 Hydra 的 hierarchical static configuration 设计。
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = MapdnMultiScaleTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = MapdnMultiScaleEvalAlgoConfig
    _env_id: ClassVar = EnvId.MAPDN
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值（嵌套结构）
    # ════════════════════════════════════════════════════════════════
    env_cfg: MapdnMultiScaleEnvConfig = field(default_factory=MapdnMultiScaleEnvConfig)
    eval_env_cfg: MapdnMultiScaleEvalEnvConfig = field(
        default_factory=MapdnMultiScaleEvalEnvConfig
    )
    train_algo_cfg: MapdnMultiScaleTrainAlgoConfig = field(
        default_factory=MapdnMultiScaleTrainAlgoConfig
    )
    eval_algo_cfg: MapdnMultiScaleEvalAlgoConfig = field(
        default_factory=MapdnMultiScaleEvalAlgoConfig
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-mapdn-multi-scale",
            group="main",
            tags=["multi-scale", "mapdn"],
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


# ════════════════════════════════════════════════════════════════
# Baseline 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class MapdnMultiScaleBaselineConfig(MapdnMultiScaleConfig):
    """
    MAPDN Multi-Scale Baseline 配置类

    通过配置开关实现 Baseline（关闭扩展观测和暂态奖励，但保留相同课程学习）。
    """

    env_cfg: MapdnMultiScaleEnvConfig = field(
        default_factory=lambda: MapdnMultiScaleEnvConfig(
            scale=MapdnSceneScale.SMALL_33,
            transient_reward_enabled=False,  # 关闭暂态奖励
            extended_obs_enabled=False,  # 关闭扩展观测
        )
    )
    eval_env_cfg: MapdnMultiScaleEvalEnvConfig = field(
        default_factory=lambda: MapdnMultiScaleEvalEnvConfig(
            scale=MapdnSceneScale.SMALL_33,
            transient_reward_enabled=False,  # 关闭暂态奖励
            extended_obs_enabled=False,  # 关闭扩展观测
        )
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-mapdn-multi-scale",
            group="baseline",
            tags=["baseline", "mapdn", "multi-scale"],
            sync_tensorboard=True,
        )
    )
