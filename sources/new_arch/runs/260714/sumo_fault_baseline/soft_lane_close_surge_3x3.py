"""3x3 SUMO 轻中度故障场景：单条 lane 软封闭、周期性重路由并持续加车。"""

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
from mmarl.framework.envs.sumo.mmarl.events import LaneCloseEvent, LaneCloseParams
from mmarl.framework.envs.sumo.mmarl.events.traffic_surge_event import (
    inject_vehicle_batch,
)
from mmarl.framework.envs.sumo.mmarl.playbooks.base_playbook import SumoBasePlaybook
from mmarl_custom.customized_envs.sumo_transient import SumoTransientEnv
from mmarl_custom.customized_envs.sumo_transient.exp_config import (
    SumoTransientConfig,
    SumoTransientEnvConfig,
    SumoTransientEvalAlgoConfig,
    SumoTransientTrainAlgoConfig,
)

logger = get_logger(__name__)
BASELINE_CHECKPOINT = "/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models"
PLAYBOOK_IMPL_ID = "custom.sumo.soft_lane_close_surge_3x3"


@dataclass
class SoftLaneCloseSurge3x3Params(BasePlaybookParams):
    """3x3 软封闭轻中度场景参数。"""

    lane_candidates: list[str] = field(
        default_factory=lambda: [
            "1Ei_1",
            "1Si_1",
            "3Ei_1",
            "3Ni_1",
            "5Wi_1",
            "5Ni_1",
            "7Wi_1",
            "7Si_1",
        ]
    )
    lane_close_start_step: int = 100
    surge_start_step: int = 200
    surge_end_step: int = 480
    continuous_rate: float = 1.0
    random_seed: int = 1
    reroute_every_n_steps: int = 1


class SoftLaneCloseSurge3x3Playbook(SumoBasePlaybook):
    """随机软封闭一条 lane，并在后半段持续注入车流。"""

    def __init__(
        self, name: str, params: SoftLaneCloseSurge3x3Params | None = None
    ) -> None:
        super().__init__(name, params)
        seed = params.random_seed if params is not None else 1
        self._rng = random.Random(seed)
        self._selected_lane: str | None = None
        self._closed_lane_ids: list[str] = []
        self._closed_edge_name: str | None = None
        self._surge_attempted_total = 0
        self._last_reroute_step: int | None = None

    @property
    def _params(self) -> SoftLaneCloseSurge3x3Params:
        if not isinstance(self.params, SoftLaneCloseSurge3x3Params):
            raise TypeError(
                "SoftLaneCloseSurge3x3Playbook 需要 SoftLaneCloseSurge3x3Params"
            )
        return self.params

    def get_events(self) -> list[Any]:
        return []

    def on_reset(self, env: Any, ctx: dict[str, Any]) -> None:
        self._selected_lane = self._rng.choice(self._params.lane_candidates)
        self._closed_lane_ids = []
        self._closed_edge_name = None
        self._surge_attempted_total = 0
        self._last_reroute_step = None
        logger.info(
            "[SoftLaneCloseSurge3x3] 本 episode 软封闭 lane=%s, candidates=%s",
            self._selected_lane,
            self._params.lane_candidates,
        )

    def after_step(
        self, env: Any, transition: dict[str, Any], ctx: dict[str, Any]
    ) -> None:
        params = self._params
        step = int(ctx.get("step", 0))
        if step == params.lane_close_start_step:
            self._close_selected_lane(env, step)
        self._periodic_reroute(env, step)
        if params.surge_start_step <= step < params.surge_end_step:
            self._inject_continuous_surge(env, step)

    def _close_selected_lane(self, env: Any, step: int) -> None:
        if self._selected_lane is None:
            raise RuntimeError("软封闭 lane 尚未初始化")

        self._closed_edge_name = (
            self._selected_lane.rsplit("_", 1)[0]
            if "_" in self._selected_lane
            else self._selected_lane
        )
        LaneCloseEvent(
            params=LaneCloseParams(lane_id=self._selected_lane, trigger_step=step)
        ).after_step(env, {}, {"step": step})
        self._closed_lane_ids = [self._selected_lane]
        logger.info(
            "[SoftLaneCloseSurge3x3] Step %d: 软封闭 lane %s（同 edge 仍保留另一条 lane）",
            step,
            self._selected_lane,
        )
        self._reroute_affected_vehicles(env, step, reason="lane_close")

    def _periodic_reroute(self, env: Any, step: int) -> None:
        if self._closed_edge_name is None:
            return
        interval = max(1, self._params.reroute_every_n_steps)
        if step < self._params.lane_close_start_step:
            return
        if step % interval != 0:
            return
        if self._last_reroute_step == step:
            return
        self._last_reroute_step = step
        self._reroute_affected_vehicles(env, step, reason="periodic")

    def _reroute_affected_vehicles(self, env: Any, step: int, reason: str) -> None:
        edge_name = self._closed_edge_name
        if edge_name is None:
            return

        sumo = env.root_env.sumo
        candidate_ids = set()
        try:
            candidate_ids.update(sumo.vehicle.getIDList())  # type: ignore[attr-defined]
        except Exception:
            pass
        try:
            candidate_ids.update(sumo.vehicle.getLoadedIDList())  # type: ignore[attr-defined]
        except Exception:
            pass
        try:
            pending = sumo.simulation.getPendingVehicles()  # type: ignore[attr-defined]
            if pending is not None:
                candidate_ids.update(pending)
        except Exception:
            pass
        try:
            candidate_ids.update(sumo.simulation.getLoadedIDList())  # type: ignore[attr-defined]
        except Exception:
            pass

        rerouted = 0
        skipped = 0
        for veh_id in sorted(candidate_ids):
            try:
                route = sumo.vehicle.getRoute(veh_id)  # type: ignore[attr-defined]
            except Exception:
                skipped += 1
                continue
            if edge_name not in route:
                continue
            try:
                if hasattr(sumo.vehicle, "isRouteValid") and not sumo.vehicle.isRouteValid(veh_id):  # type: ignore[attr-defined]
                    logger.debug(
                        "[SoftLaneCloseSurge3x3] Step %d: veh=%s route 已失效，准备 reroute",
                        step,
                        veh_id,
                    )
                sumo.vehicle.rerouteEffort(veh_id)  # type: ignore[attr-defined]
                rerouted += 1
            except Exception:
                skipped += 1

        logger.info(
            "[SoftLaneCloseSurge3x3] Step %d: reroute(%s) 完成，edge=%s, rerouted=%d, skipped=%d",
            step,
            reason,
            edge_name,
            rerouted,
            skipped,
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
            id_prefix=f"soft_lane_surge_{step}",
            env=env,
        )
        logger.debug(
            "[SoftLaneCloseSurge3x3] Step %d: 注入 %d/%d 辆",
            step,
            added,
            count,
        )


PLAYBOOK_REGISTRY[PLAYBOOK_IMPL_ID] = SoftLaneCloseSurge3x3Playbook


@dataclass
class SoftLaneCloseSurge3x3EnvConfig(SumoTransientEnvConfig):
    """保持 3x3 baseline 兼容的软封闭训练环境。"""

    net_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml"
    route_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/routes14000.rou.xml"
    num_seconds: int = 14_430
    delta_time: int = 30
    reward_fn: str = "pressure"
    extended_obs_enabled: bool = False
    transient_reward_enabled: bool = False
    continuous_rate: float = 1.0
    random_seed: int = 1
    reroute_every_n_steps: int = 1
    lane_candidates: list[str] = field(
        default_factory=lambda: [
            "1Ei_1",
            "1Si_1",
            "3Ei_1",
            "3Ni_1",
            "5Wi_1",
            "5Ni_1",
            "7Wi_1",
            "7Si_1",
        ]
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = [
            PlaybookSpec(
                name="soft_lane_close_surge_3x3",
                impl_id=PLAYBOOK_IMPL_ID,
                params=SoftLaneCloseSurge3x3Params(
                    continuous_rate=self.continuous_rate,
                    random_seed=self.random_seed,
                    reroute_every_n_steps=self.reroute_every_n_steps,
                    lane_candidates=list(self.lane_candidates),
                ),
            )
        ]


@dataclass
class SoftLaneCloseSurge3x3EvalEnvConfig(SoftLaneCloseSurge3x3EnvConfig):
    """训练同分布评估配置。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.eval_playbook_specs = list(self.playbook_specs)


@dataclass
class SoftLaneCloseSurge3x3TrainAlgoConfig(SumoTransientTrainAlgoConfig):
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
            episode_length=480,
            eval_interval=20,
        )
    )


@dataclass
class SoftLaneCloseSurge3x3EvalAlgoConfig(SumoTransientEvalAlgoConfig):
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=1,
            eval_episodes=10,
        )
    )


@dataclass
class RunConfig(SumoTransientConfig):
    """从 3x3 MAPPO baseline 续训软封闭轻中度场景。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    mode: RunMode = RunMode.TRAIN
    env_cfg: SoftLaneCloseSurge3x3EnvConfig = field(
        default_factory=SoftLaneCloseSurge3x3EnvConfig
    )
    eval_env_cfg: SoftLaneCloseSurge3x3EvalEnvConfig = field(
        default_factory=SoftLaneCloseSurge3x3EvalEnvConfig
    )
    train_algo_cfg: SoftLaneCloseSurge3x3TrainAlgoConfig = field(
        default_factory=SoftLaneCloseSurge3x3TrainAlgoConfig
    )
    eval_algo_cfg: SoftLaneCloseSurge3x3EvalAlgoConfig = field(
        default_factory=SoftLaneCloseSurge3x3EvalAlgoConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=BASELINE_CHECKPOINT)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-fault-baseline",
            group="soft_lane_close_surge_3x3",
            tags=[
                "sumo",
                "3x3",
                "mappo",
                "soft-lane-close",
                "continuous-surge",
                "reroute",
            ],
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
