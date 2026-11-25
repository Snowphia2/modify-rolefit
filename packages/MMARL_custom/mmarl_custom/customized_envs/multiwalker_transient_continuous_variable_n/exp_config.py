"""
MultiWalker 可变 Agent 数量连续暂态环境配置

核心特性：
- n_walkers 可配置（支持 n=2,5,6,7,8,9）
- Observation one-hot 编码维度自动适配 n_walkers
- 课程学习 Outage 阶段自动分配（固定 10M 步，平均分配给每个 walker）
- Eval Playbook outage_walker_indices 自动生成

课程学习策略：
- 阶段 1 (0-20M)：无扰动
- 阶段 2 (20M-30M)：连续 Weight 扰动 [0.2, 2.0]
- 阶段 3 (30M-40M)：Outage 扰动（固定 80%，10M 步平均分配给每个 walker）
"""

from dataclasses import dataclass, field
from typing import ClassVar

from mmarl.framework.core.configs.algo_configs import (
    MultiAlgoEvalConfig,
)
from mmarl.framework.core.configs.configs import (
    WandbConfig,
    CheckpointConfig,
    ExperimentConfig,
    SweepConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core.env.plugins.core.metrics import (
    MetricSpec,
    RankGroup,
    RankGroupedMetricParams,
)
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.core import EnvId, AlgoId

# ════════════════════════════════════════════════════════════════
# 导入父类配置
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    ContinuousEnvConfig,
    ContinuousEvalEnvConfig,
    ContinuousTrainAlgoConfig,
    ContinuousEvalAlgoConfig,
)

# ════════════════════════════════════════════════════════════════
# 导入 Metric 模块以确保注册到 METRIC_REGISTRY
# ════════════════════════════════════════════════════════════════
from mmarl_custom.customized_envs.multiwalker_transient.overrides.metrics import (
    TransientPhaseMetric,  # noqa: F401
)

# 导入 Playbook 参数
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_curriculum_playbook import (
    ContinuousCurriculumParams,
    ContinuousStageParams,
    ContinuousEventType,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_grid_playbook import (
    ContinuousGridParams,
    DisturbanceWindow,
)


# ════════════════════════════════════════════════════════════════
# 环境配置：训练用
# ════════════════════════════════════════════════════════════════


@dataclass
class VariableNEnvConfig(ContinuousEnvConfig):
    """
    可变 Agent 数量连续暂态环境配置（训练）

    新增字段：
    - n_walkers: Agent 数量（可配置，默认 3）

    课程学习策略：
    - 阶段 1 (0-20M)：无扰动
    - 阶段 2 (20M-30M)：连续 Weight 扰动 [0.2, 2.0]
    - 阶段 3 (30M-40M)：Outage 扰动（固定 80%，10M 步平均分配给每个 walker）
    """

    # ════════════════════════════════════════════════════════════════
    # 新增字段：Agent 数量（Hydra 可配置）
    # ════════════════════════════════════════════════════════════════
    n_walkers: int = 3

    def __post_init__(self) -> None:
        """初始化后处理：设置基础配置和动态生成 Outage 阶段"""
        # ════════════════════════════════════════════════════════════════
        # 保存 n_walkers 的原始值（父类 __post_init__ 会覆盖它）
        # ════════════════════════════════════════════════════════════════
        n_walkers_value = self.n_walkers

        # ════════════════════════════════════════════════════════════════
        # 基础配置（调用父类，设置基础字段）
        # ════════════════════════════════════════════════════════════════
        super().__post_init__()

        # ════════════════════════════════════════════════════════════════
        # 恢复 n_walkers（使用 dataclass 字段值，覆盖父类设置的默认值 3）
        # ════════════════════════════════════════════════════════════════
        self.n_walkers = n_walkers_value

        # ════════════════════════════════════════════════════════════════
        # 动态生成 Outage 阶段（固定 10M 步，平均分配给每个 walker）
        # ════════════════════════════════════════════════════════════════
        outage_stages = self._generate_outage_stages(self.n_walkers)

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：使用连续课程学习 Playbook
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="continuous_curriculum",
                impl_id="custom.continuous.curriculum",
                params=ContinuousCurriculumParams(
                    stages=[
                        # 阶段 2：20M-30M 步，连续 Weight 扰动
                        ContinuousStageParams(
                            start_step=20_000_000,
                            end_step=30_000_000,
                            event_type=ContinuousEventType.WEIGHT_CHANGE,
                            trigger_prob=0.004,  # 1000 步内约 1-2 次
                        ),
                        # 阶段 3：30M-40M 步，Outage 扰动（动态生成）
                        *outage_stages,
                    ],
                    min_trigger_step=200,  # step >= 200 才触发
                    disturbance_duration=300,  # 持续 300 步
                    weight_min=0.2,
                    weight_max=2.0,
                    outage_reduction=0.8,
                ),
            ),
        ]

    def _generate_outage_stages(self, n_walkers: int) -> list[ContinuousStageParams]:
        """
        固定 10M 步 Outage 训练时间，平均分配给每个 walker

        例如：n=3 时，每个 walker 约 3.33M 步
        例如：n=9 时，每个 walker 约 1.11M 步

        :param n_walkers: Agent 数量
        :return: Outage 阶段列表
        """
        outage_start = 30_000_000
        outage_end = 40_000_000
        total_outage_steps = outage_end - outage_start
        per_walker_steps = total_outage_steps // n_walkers

        stages = []
        for i in range(n_walkers):
            start = outage_start + i * per_walker_steps
            # 最后一个 walker 使用 outage_end，确保覆盖完整区间
            end = start + per_walker_steps if i < n_walkers - 1 else outage_end
            stages.append(
                ContinuousStageParams(
                    start_step=start,
                    end_step=end,
                    event_type=ContinuousEventType.OUTAGE,
                    trigger_prob=0.004,  # 1000 步内约 1-2 次
                    outage_walker_idx=i,
                )
            )
        return stages


# ════════════════════════════════════════════════════════════════
# 环境配置：评估用
# ════════════════════════════════════════════════════════════════


@dataclass
class VariableNEvalEnvConfig(ContinuousEvalEnvConfig):
    """
    可变 Agent 数量连续暂态环境评估配置

    特性：
    - max_cycles = 2000（双窗口扰动需要更长 episode）
    - 参数网格测试：10 个连续权重 + n_walkers 个 outage
    - 双窗口扰动：200-700 和 1200-1700
    - outage_walker_indices 根据 n_walkers 动态生成
    """

    # ════════════════════════════════════════════════════════════════
    # 新增字段：Agent 数量（Hydra 可配置）
    # ════════════════════════════════════════════════════════════════
    n_walkers: int = 3

    def __post_init__(self) -> None:
        """初始化后处理"""
        # ════════════════════════════════════════════════════════════════
        # 保存 n_walkers 的原始值（父类 __post_init__ 会覆盖它）
        # ════════════════════════════════════════════════════════════════
        n_walkers_value = self.n_walkers

        # ════════════════════════════════════════════════════════════════
        # 基础配置（调用父类，设置基础字段）
        # ════════════════════════════════════════════════════════════════
        super().__post_init__()

        # ════════════════════════════════════════════════════════════════
        # 恢复 n_walkers（使用 dataclass 字段值，覆盖父类设置的默认值 3）
        # ════════════════════════════════════════════════════════════════
        self.n_walkers = n_walkers_value

        # ════════════════════════════════════════════════════════════════
        # Eval Playbook 配置：动态生成 outage_walker_indices
        # ════════════════════════════════════════════════════════════════
        # 参数网格总数：10 个权重 + n_walkers 个 outage

        self.eval_playbook_specs = [
            PlaybookSpec(
                name="continuous_grid",
                impl_id="custom.continuous.grid",
                params=ContinuousGridParams(
                    num_weight_groups=10,
                    weight_min=0.2,
                    weight_max=2.0,
                    outage_walker_indices=list(
                        range(self.n_walkers)
                    ),  # [0, 1, ..., n-1]
                    outage_reduction=0.8,
                    windows=[
                        DisturbanceWindow(trigger_step=200, restore_step=700),
                        DisturbanceWindow(trigger_step=1200, restore_step=1700),
                    ],
                ),
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置：使用分组 Metric 区分不同负载组
        # ════════════════════════════════════════════════════════════════
        default_metrics = self.get_default_metric_specs()

        # 定义分组配置（small, large, outage）
        # small: ranks [0, 1, 2, 3, 4] (前 5 个权重)
        # large: ranks [6, 7, 8, 9, 10] (后 5 个权重，注意跳过 rank 5)
        # outage: ranks [10, 11, ..., 10+n_walkers-1] (所有 outage)
        small_ranks = list(range(5))  # [0, 1, 2, 3, 4]
        large_ranks = list(range(6, 11))  # [6, 7, 8, 9, 10]
        outage_start_rank = 11
        outage_ranks = list(
            range(outage_start_rank, outage_start_rank + self.n_walkers)
        )

        rank_groups = [
            RankGroup(name="small", ranks=small_ranks),  # Load_add_small
            RankGroup(name="large", ranks=large_ranks),  # Load_add_large
            RankGroup(name="outage", ranks=outage_ranks),  # Load_add_outage
        ]
        grouped_params_template = RankGroupedMetricParams(
            groups=rank_groups,
            include_overall=True,  # 同时输出总体统计
        )

        # 过滤掉需要分组的 metric，替换为分组版本
        metrics_to_group = {"package_angle", "early_stop", "package_x", "delta_angle"}
        filtered_metrics = [
            m for m in default_metrics if m.name not in metrics_to_group
        ]

        # 添加分组版本的 metric
        grouped_metrics = [
            # package_angle 分组版本
            MetricSpec(
                name="package_angle",
                impl_id="multiwalker.package_angle",
                grouped_params=grouped_params_template,
            ),
            # early_stop 分组版本
            MetricSpec(
                name="early_stop",
                impl_id="multiwalker.early_stop",
                grouped_params=grouped_params_template,
            ),
            # package_x 分组版本
            MetricSpec(
                name="package_x",
                impl_id="multiwalker.package_progress",
                grouped_params=grouped_params_template,
            ),
            # delta_angle 分组版本
            MetricSpec(
                name="delta_angle",
                impl_id="multiwalker.delta_angle",
                grouped_params=grouped_params_template,
            ),
        ]

        self.metric_cfgs = [
            *filtered_metrics,
            *grouped_metrics,
            MetricSpec(
                name="transient_phase",
                impl_id="multiwalker.transient_phase",
                params=None,
            ),
        ]

        # ════════════════════════════════════════════════════════════════
        # 更新 eval 配置中的 n_eval_rollout_threads 和 eval_episodes
        # ════════════════════════════════════════════════════════════════
        # 注意：这里不能直接修改 eval，需要在 RunConfig 中处理


# ════════════════════════════════════════════════════════════════
# 算法配置（复用父类）
# ════════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════════
# Hydra 配置类
# ════════════════════════════════════════════════════════════════


@dataclass
class VariableNRunConfig(HydraRunConfig):
    """可变 Agent 数量连续暂态环境运行配置类"""

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = ContinuousTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = ContinuousEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════
    env_cfg: VariableNEnvConfig = field(default_factory=VariableNEnvConfig)
    eval_env_cfg: VariableNEvalEnvConfig = field(default_factory=VariableNEvalEnvConfig)

    train_algo_cfg: ContinuousTrainAlgoConfig = field(
        default_factory=ContinuousTrainAlgoConfig
    )
    eval_algo_cfg: ContinuousEvalAlgoConfig = field(
        default_factory=ContinuousEvalAlgoConfig
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-transient-continuous-variable-n",
            group="multiwalker",
            tags=["transient", "continuous", "variable_n"],
            sync_tensorboard=True,
        )
    )

    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            from_experiment=None,
            path=None,
        )
    )

    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="sweep.yaml",
            n_agents=4,
            agent_delay=1,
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

        同时根据 n_walkers 动态调整 eval 配置的 n_eval_rollout_threads。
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
            effective_algo_id = getattr(algo_cfg, "algo_id")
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

            # ════════════════════════════════════════════════════════════
            # 动态调整 eval 配置的 n_eval_rollout_threads
            # ════════════════════════════════════════════════════════════
            # 参数网格总数：10 个权重 + n_walkers 个 outage
            n_walkers = env_cfg.n_walkers
            total_grid_size = 10 + n_walkers
            specs = getattr(env_cfg, "eval_playbook_specs", None)
            if specs:
                params = getattr(specs[0], "params", None)
                explicit_entries = getattr(params, "explicit_entries", None)
                if explicit_entries is not None:
                    total_grid_size = len(explicit_entries)

            # 更新 eval 配置
            if hasattr(algo_cfg, "eval"):
                algo_cfg.eval.n_eval_rollout_threads = total_grid_size
                algo_cfg.eval.eval_episodes = total_grid_size

        return ExperimentConfig(
            env_id=self._env_id,
            env_cfg=env_cfg,
            algo_id=effective_algo_id,
            algo_cfg=algo_cfg,
            wandb=getattr(self, "wandb", None),
            run_group=getattr(self, "run_group", None) or RunGroupConfig(),
        )


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "VariableNEnvConfig",
    "VariableNEvalEnvConfig",
    "VariableNRunConfig",
]
