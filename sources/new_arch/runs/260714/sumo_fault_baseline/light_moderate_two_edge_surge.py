"""4x4 SUMO 轻中度故障训练：随机双 edge 封闭与持续加车。"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, ClassVar

import hydra
from hydra.core.config_store import ConfigStore

from common_logger import get_logger
from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.algo_configs import PPOParamConfig
from mmarl.framework.core.configs.configs import (
    CheckpointConfig,
    EvalConfig,
    ModelConfig,
    TrainConfig,
    WandbConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.env.plugins.core.playbooks import (
    PLAYBOOK_REGISTRY,
    BasePlaybookParams,
    PlaybookSpec,
)
from mmarl.framework.envs.sumo.mmarl.events.traffic_surge_event import (
    inject_vehicle_batch,
)
from mmarl.framework.envs.sumo.mmarl.events import LaneCloseEvent, LaneCloseParams
from mmarl.framework.envs.sumo.mmarl.playbooks.base_playbook import SumoBasePlaybook
from mmarl_custom.customized_envs.sumo_transient import SumoTransientEnv
from mmarl_custom.customized_envs.sumo_transient.exp_config import (
    SumoTransientConfig,
    SumoTransientEnvConfig,
    SumoTransientEvalAlgoConfig,
    SumoTransientTrainAlgoConfig,
)


logger = get_logger(__name__)
BASELINE_CHECKPOINT = "/root/2512-mmarl/mmarl_models/sumo_baseline_raw/models"
PLAYBOOK_IMPL_ID = "custom.sumo.two_edge_continuous_surge"


@dataclass
class TwoEdgeSurgeParams(BasePlaybookParams):
    """轻中度场景的固定时间窗与安全双 edge 候选。"""

    edge_pair_candidates: list[list[str]] = field(
        default_factory=lambda: [
            ["A0B0_1", "C2D2_1"],
            ["A1B1_1", "C3D3_1"],
            ["B0C0_1", "B2C2_1"],
            ["B1C1_1", "B3C3_1"],
        ]
    )
    lane_close_start_step: int = 160
    lane_close_end_step: int = 340
    surge_start_step: int = 190
    surge_end_step: int = 340
    continuous_rate: float = 0.8


class TwoEdgeContinuousSurgePlaybook(SumoBasePlaybook):
    """关闭两个单向 edge，并在重叠窗口持续注入额外车流。"""

    def __init__(self, name: str, params: TwoEdgeSurgeParams | None = None) -> None:
        super().__init__(name, params)
        self._selected_lanes: list[str] | None = None
        self._closed_lane_ids: list[str] = []
        self._surge_attempted_total = 0

    @property
    def _params(self) -> TwoEdgeSurgeParams:
        if not isinstance(self.params, TwoEdgeSurgeParams):
            raise TypeError("TwoEdgeContinuousSurgePlaybook 需要 TwoEdgeSurgeParams")
        return self.params

    def get_events(self) -> list[Any]:
        return []

    def on_reset(self, env: Any, ctx: dict[str, Any]) -> None:
        self._selected_lanes = random.choice(self._params.edge_pair_candidates)
        self._closed_lane_ids = []
        self._surge_attempted_total = 0
        logger.info("[TwoEdgeSurge] 本 episode 候选封路: %s", self._selected_lanes)

    def after_step(
        self, env: Any, transition: dict[str, Any], ctx: dict[str, Any]
    ) -> None:
        params = self._params
        step = int(ctx.get("step", 0))
        if step == params.lane_close_start_step:
            self._close_selected_edges(env, step)
        if params.surge_start_step <= step < params.surge_end_step:
            self._inject_continuous_surge(env, step)
        if step == params.lane_close_end_step:
            self._restore_edges(env, step)

    def _close_selected_edges(self, env: Any, step: int) -> None:
        if self._selected_lanes is None:
            raise RuntimeError("封路候选尚未初始化")

        for lane_id in self._selected_lanes:
            LaneCloseEvent(
                params=LaneCloseParams(lane_id=lane_id, trigger_step=step)
            ).after_step(env, {}, {"step": step})
            self._closed_lane_ids.append(lane_id)

        logger.info(
            "[TwoEdgeSurge] Step %d: 关闭双 lane %s",
            step,
            self._selected_lanes,
        )

    def _inject_continuous_surge(self, env: Any, step: int) -> None:
        params = self._params
        expected_total = int(
            (step - params.surge_start_step + 1) * params.continuous_rate
        )
        count = expected_total - self._surge_attempted_total
        if count <= 0:
            return

        self._surge_attempted_total += count
        added = inject_vehicle_batch(
            sumo=env.root_env.sumo,
            count=count,
            route_ids=None,
            depart_lane="best",
            depart_speed="max",
            id_prefix=f"light_surge_{step}",
            env=env,
        )
        logger.debug("[TwoEdgeSurge] Step %d: 注入 %d/%d 辆", step, added, count)

    def _restore_edges(self, env: Any, step: int) -> None:
        sumo = env.root_env.sumo
        for lane_id in self._closed_lane_ids:
            sumo.lane.setDisallowed(lane_id, [])
        logger.info(
            "[TwoEdgeSurge] Step %d: 恢复 %d 条车道",
            step,
            len(self._closed_lane_ids),
        )
        self._closed_lane_ids = []


PLAYBOOK_REGISTRY[PLAYBOOK_IMPL_ID] = TwoEdgeContinuousSurgePlaybook


@dataclass
class LightModerateEnvConfig(SumoTransientEnvConfig):
    """保持 4x4 raw baseline 兼容的训练环境。"""

    num_seconds: int = 3_600
    delta_time: int = 5
    reward_fn: str = "diff-waiting-time"
    extended_obs_enabled: bool = False
    transient_reward_enabled: bool = False
    continuous_rate: float = 0.8

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = [
            PlaybookSpec(
                name="light_moderate_two_edge_surge",
                impl_id=PLAYBOOK_IMPL_ID,
                params=TwoEdgeSurgeParams(continuous_rate=self.continuous_rate),
            )
        ]


@dataclass
class LightModerateEvalEnvConfig(LightModerateEnvConfig):
    """训练同分布评估配置。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.eval_playbook_specs = list(self.playbook_specs)


@dataclass
class LightModerateTrainAlgoConfig(SumoTransientTrainAlgoConfig):
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(hidden_sizes=[128, 128])
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.99,
            ppo_epoch=10,
            critic_epoch=5,
            actor_num_mini_batch=4,
            share_param=True,
            fixed_order=True,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=2_000_000,
            n_rollout_threads=10,
            episode_length=719,
            eval_interval=20,
        )
    )


@dataclass
class LightModerateEvalAlgoConfig(SumoTransientEvalAlgoConfig):
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=1,
            eval_episodes=10,
        )
    )


@dataclass
class RunConfig(SumoTransientConfig):
    """从 4x4 raw MAPPO baseline 续训轻中度双封路场景。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    mode: RunMode = RunMode.TRAIN
    env_cfg: LightModerateEnvConfig = field(default_factory=LightModerateEnvConfig)
    eval_env_cfg: LightModerateEvalEnvConfig = field(
        default_factory=LightModerateEvalEnvConfig
    )
    train_algo_cfg: LightModerateTrainAlgoConfig = field(
        default_factory=LightModerateTrainAlgoConfig
    )
    eval_algo_cfg: LightModerateEvalAlgoConfig = field(
        default_factory=LightModerateEvalAlgoConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=BASELINE_CHECKPOINT)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-fault-baseline",
            group="light_moderate_two_edge_surge",
            tags=["sumo", "4x4", "mappo", "two-edge", "continuous-surge"],
            sync_tensorboard=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    SumoTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
