"""
斜坡地形评估运行配置

核心特性：
- 30 个 rank 对应 30 个斜坡角度（0.5-15 度，每 rank 增加 0.5 度）
- 地形模式：[平地(50步) -> 上坡斜面(100步) -> 平地(剩余)]
- TimeSeries Metrics：package_angle_ts, package_angular_velocity_ts, package_angle_derivative_ts
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar, TYPE_CHECKING

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec, BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.core.env.plugins.core.metrics import (
    MetricSpec,
    RankGroup,
    RankGroupedMetricParams,
)
from mmarl.framework.core.configs.configs import (
    WandbConfig,
    CheckpointConfig,
    SweepConfig,
    ExperimentConfig,
)
from mmarl.framework.core import EnvId, AlgoId
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous_no_outage import (
    MultiWalkerTransientContinuousNoOutageEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous_no_outage.exp_config import (
    NoOutageContinuousEnvConfig,
    NoOutageContinuousTrainAlgoConfig,
    NoOutageContinuousEvalAlgoConfig,
)
from mmarl_custom.customized_envs.multiwalker_transient.exp_config import (
    TransientEvalEnvConfig,
)
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


# ════════════════════════════════════════════════════════════════
# Playbook 定义
# ════════════════════════════════════════════════════════════════


@dataclass
class SlopeTerrainGridParams(BasePlaybookParams):
    """斜坡地形网格参数"""

    num_ranks: int = 30
    angle_start: float = 0.5  # 起始角度
    angle_step: float = 0.5  # 每 rank 增加角度
    flat_before_length: int = 50
    slope_length: int = 100


class SlopeTerrainGridPlaybook(MultiWalkerBasePlaybook):
    """
    斜坡地形网格 Playbook

    在 reset 时根据 rank 设置 terrain_config。
    """

    def __init__(self, name: str, params: SlopeTerrainGridParams | None = None) -> None:
        if params is None:
            params = SlopeTerrainGridParams()
        super().__init__(name, params=params)

    def get_events(self) -> list["EventSpec"]:
        return []

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时设置 terrain_config"""
        rank = ctx.get("env_rank", 0)
        episode_count = ctx.get("episode_count", 1)
        params = self.params
        assert isinstance(params, SlopeTerrainGridParams)

        root_env = env.root_env
        if root_env is None:
            return

        # 计算角度：rank 0 = 0.5°, rank 29 = 15°
        angle = params.angle_start + rank * params.angle_step

        # 设置地形配置
        root_env.terrain_config = [
            {"type": "flat", "length": params.flat_before_length},
            {"type": "up", "length": params.slope_length, "angle": angle},
            {"type": "flat", "length": 400},
        ]

        logger.info(
            "[SlopeTerrainGrid] Episode %d, Rank %d: 角度=%.1f°",
            episode_count,
            rank,
            angle,
        )

    def before_step(
        self,
        env: "MMARLMultiWalkerEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        pass


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


@dataclass
class SlopeTerrainEvalEnvConfig(TransientEvalEnvConfig):
    """斜坡地形评估配置"""

    reward_mode: str = "phase_reward"
    baseline_compatible_obs: bool = False
    terrain_roughness: float = 0.2

    def __post_init__(self) -> None:
        self.scenario = "raw"
        self.terminate_reward = -10.0
        self.terrain_length = 600
        self.max_cycles = 1500
        self.n_walkers = 3

        # Playbook 配置
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="slope_terrain_grid",
                impl_id="custom.slope_terrain.grid",
                params=SlopeTerrainGridParams(),
            ),
        ]

        # Metrics 配置
        default_metrics = self.get_default_metric_specs()

        # 分组：low(0-9), medium(10-19), high(20-29)
        rank_groups = [
            RankGroup(name="low", ranks=list(range(0, 10))),
            RankGroup(name="medium", ranks=list(range(10, 20))),
            RankGroup(name="high", ranks=list(range(20, 30))),
        ]
        grouped_params = RankGroupedMetricParams(
            groups=rank_groups, include_overall=True
        )

        metrics_to_group = {"package_angle", "early_stop", "package_x", "delta_angle"}
        filtered_metrics = [
            m for m in default_metrics if m.name not in metrics_to_group
        ]

        grouped_metrics = [
            MetricSpec(
                name="package_angle",
                impl_id="multiwalker.package_angle",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="early_stop",
                impl_id="multiwalker.early_stop",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="package_x",
                impl_id="multiwalker.package_progress",
                grouped_params=grouped_params,
            ),
            MetricSpec(
                name="delta_angle",
                impl_id="multiwalker.delta_angle",
                grouped_params=grouped_params,
            ),
        ]

        # TimeSeries Metrics
        time_series_metrics = [
            MetricSpec(
                name="package_angle_ts",
                impl_id="multiwalker.package_angle_ts",
                params=None,
            ),
            MetricSpec(
                name="package_angular_velocity_ts",
                impl_id="multiwalker.package_angular_velocity_ts",
                params=None,
            ),
            MetricSpec(
                name="package_angle_derivative_ts",
                impl_id="multiwalker.package_angle_derivative_ts",
                params=None,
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
            *time_series_metrics,
        ]

    def to_harl_env_args(self) -> dict[str, Any]:
        env_args = super().to_harl_env_args()
        if "custom" not in env_args:
            env_args["custom"] = {}
        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs
        env_args["custom"]["terrain_roughness"] = self.terrain_roughness
        env_args["custom"]["reward_mode"] = self.reward_mode
        return env_args


# ════════════════════════════════════════════════════════════════
# RunConfig
# ════════════════════════════════════════════════════════════════


@dataclass
class SlopeTerrainRunConfig(HydraRunConfig):
    """斜坡地形评估运行配置"""

    _train_algo_cfg_cls: ClassVar = NoOutageContinuousTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = NoOutageContinuousEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO

    env_cfg: NoOutageContinuousEnvConfig = field(
        default_factory=NoOutageContinuousEnvConfig
    )
    eval_env_cfg: SlopeTerrainEvalEnvConfig = field(
        default_factory=SlopeTerrainEvalEnvConfig
    )
    train_algo_cfg: NoOutageContinuousTrainAlgoConfig = field(
        default_factory=NoOutageContinuousTrainAlgoConfig
    )
    eval_algo_cfg: NoOutageContinuousEvalAlgoConfig = field(
        default_factory=NoOutageContinuousEvalAlgoConfig
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-slope-terrain-eval",
            group="multiwalker",
            tags=["slope_terrain", "eval"],
            sync_tensorboard=True,
        )
    )

    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(from_experiment=None, path=None)
    )

    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="sweep.yaml", n_agents=4, agent_delay=1
        )
    )

    def to_experiment(self) -> ExperimentConfig:
        from mmarl.framework.core.configs.configs import RunGroupConfig

        if self.mode == RunMode.TRAIN:
            env_cfg = self.env_cfg
            algo_cfg = self.train_algo_cfg
        else:
            env_cfg = self.eval_env_cfg
            algo_cfg = self.eval_algo_cfg

        return ExperimentConfig(
            env_id=self._env_id,
            env_cfg=env_cfg,
            algo_id=self._algo_id,
            algo_cfg=algo_cfg,
            wandb=getattr(self, "wandb", None),
            run_group=getattr(self, "run_group", None) or RunGroupConfig(),
        )


# ════════════════════════════════════════════════════════════════
# Hydra 入口
# ════════════════════════════════════════════════════════════════


@dataclass
class RunConfig(SlopeTerrainRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.EVAL


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    # 注册 Playbook
    from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY

    PLAYBOOK_REGISTRY["custom.slope_terrain.grid"] = SlopeTerrainGridPlaybook

    # 启用 Override（使用现有的 NoOutageContinuousOverrideConfig）
    from mmarl_custom.customized_envs.multiwalker_transient_continuous_no_outage.overrides import (
        NoOutageContinuousOverrideConfig,
    )

    override_cfg = NoOutageContinuousOverrideConfig()
    override_cfg.configure()

    # 运行
    MultiWalkerTransientContinuousNoOutageEnv.run(cfg)


if __name__ == "__main__":
    main()
