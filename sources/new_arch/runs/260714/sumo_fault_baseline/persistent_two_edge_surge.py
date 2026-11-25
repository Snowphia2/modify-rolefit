"""4x4 SUMO 持续封路场景：随机双 lane 封闭且不恢复，并持续定向加车。"""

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
PLAYBOOK_IMPL_ID = "custom.sumo.persistent_two_edge_surge"


@dataclass
class PersistentTwoEdgeSurgeParams(BasePlaybookParams):
    """持续封路场景的固定时间窗与安全双 lane 候选。"""

    edge_pair_candidates: list[list[str]] = field(
        default_factory=lambda: [
            ["A0B0_1", "C2D2_1"],
            ["A1B1_1", "C3D3_1"],
            ["B0C0_1", "B2C2_1"],
            ["B1C1_1", "B3C3_1"],
        ]
    )
    lane_close_start_step: int = 160
    surge_start_step: int = 190
    surge_end_step: int = 400
    continuous_rate: float = 3.0
    surge_route_mode: str = "west_to_east"


class PersistentTwoEdgeSurgePlaybook(SumoBasePlaybook):
    """关闭两个单向 lane 且不恢复，并在窗口内持续注入额外车流。"""

    def __init__(
        self, name: str, params: PersistentTwoEdgeSurgeParams | None = None
    ) -> None:
        super().__init__(name, params)
        self._selected_lanes: list[str] | None = None
        self._closed_lane_ids: list[str] = []
        self._surge_attempted_total = 0
        self._surge_route_ids: list[str] | None = None

    @property
    def _params(self) -> PersistentTwoEdgeSurgeParams:
        if not isinstance(self.params, PersistentTwoEdgeSurgeParams):
            raise TypeError(
                "PersistentTwoEdgeSurgePlaybook 需要 PersistentTwoEdgeSurgeParams"
            )
        return self.params

    def get_events(self) -> list[Any]:
        return []

    def on_reset(self, env: Any, ctx: dict[str, Any]) -> None:
        self._selected_lanes = random.choice(self._params.edge_pair_candidates)
        self._closed_lane_ids = []
        self._surge_attempted_total = 0
        self._surge_route_ids = None
        logger.info(
            "[PersistentTwoEdgeSurge] 本 episode 候选封路: %s", self._selected_lanes
        )

    def after_step(
        self, env: Any, transition: dict[str, Any], ctx: dict[str, Any]
    ) -> None:
        params = self._params
        step = int(ctx.get("step", 0))
        if step == params.lane_close_start_step:
            self._close_selected_edges(env, step)
        if params.surge_start_step <= step < params.surge_end_step:
            self._inject_continuous_surge(env, step)

    def _close_selected_edges(self, env: Any, step: int) -> None:
        if self._selected_lanes is None:
            raise RuntimeError("封路候选尚未初始化")

        for lane_id in self._selected_lanes:
            LaneCloseEvent(
                params=LaneCloseParams(lane_id=lane_id, trigger_step=step)
            ).after_step(env, {}, {"step": step})
            self._closed_lane_ids.append(lane_id)

        logger.info(
            "[PersistentTwoEdgeSurge] Step %d: 关闭双 lane %s",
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

        route_ids = self._resolve_surge_route_ids(env)
        if not route_ids:
            logger.warning(
                "[PersistentTwoEdgeSurge] Step %d: 未找到可用于定向加车的 route_ids，跳过注入",
                step,
            )
            return

        self._surge_attempted_total += count
        added = inject_vehicle_batch(
            sumo=env.root_env.sumo,
            count=count,
            route_ids=route_ids,
            depart_lane="best",
            depart_speed="max",
            id_prefix=f"persistent_surge_{step}",
            env=env,
        )
        logger.debug(
            "[PersistentTwoEdgeSurge] Step %d: 注入 %d/%d 辆（mode=%s, routes=%d）",
            step,
            added,
            count,
            params.surge_route_mode,
            len(route_ids),
        )

    def _resolve_surge_route_ids(self, env: Any) -> list[str]:
        if self._surge_route_ids is not None:
            return self._surge_route_ids

        sumo = env.root_env.sumo
        route_ids = list(sumo.route.getIDList())
        if self._params.surge_route_mode == "west_to_east":
            self._surge_route_ids = [
                route_id
                for route_id in route_ids
                if self._is_west_to_east_route(sumo.route.getEdges(route_id))
            ]
        else:
            self._surge_route_ids = route_ids

        logger.info(
            "[PersistentTwoEdgeSurge] 定向加车模式=%s, 可用 routes=%d",
            self._params.surge_route_mode,
            len(self._surge_route_ids),
        )
        return self._surge_route_ids

    @staticmethod
    def _is_west_to_east_route(edges: list[str] | tuple[str, ...]) -> bool:
        if not edges:
            return False
        start_edge = edges[0]
        end_edge = edges[-1]
        return start_edge.startswith("left") and end_edge.startswith("right")


PLAYBOOK_REGISTRY[PLAYBOOK_IMPL_ID] = PersistentTwoEdgeSurgePlaybook


@dataclass
class PersistentTwoEdgeSurgeEnvConfig(SumoTransientEnvConfig):
    """保持 4x4 raw baseline 兼容的持续封路训练环境。"""

    num_seconds: int = 3_600
    delta_time: int = 5
    reward_fn: str = "diff-waiting-time"
    extended_obs_enabled: bool = False
    transient_reward_enabled: bool = False
    continuous_rate: float = 3.0
    surge_route_mode: str = "west_to_east"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = [
            PlaybookSpec(
                name="persistent_two_edge_surge",
                impl_id=PLAYBOOK_IMPL_ID,
                params=PersistentTwoEdgeSurgeParams(
                    continuous_rate=self.continuous_rate,
                    surge_route_mode=self.surge_route_mode,
                ),
            )
        ]


@dataclass
class PersistentTwoEdgeSurgeEvalEnvConfig(PersistentTwoEdgeSurgeEnvConfig):
    """训练同分布评估配置。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.eval_playbook_specs = list(self.playbook_specs)


@dataclass
class PersistentTwoEdgeSurgeTrainAlgoConfig(SumoTransientTrainAlgoConfig):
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
class PersistentTwoEdgeSurgeEvalAlgoConfig(SumoTransientEvalAlgoConfig):
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=1,
            eval_episodes=10,
        )
    )


@dataclass
class RunConfig(SumoTransientConfig):
    """从 4x4 raw MAPPO baseline 续训持续封路双 lane 场景。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    mode: RunMode = RunMode.TRAIN
    env_cfg: PersistentTwoEdgeSurgeEnvConfig = field(
        default_factory=PersistentTwoEdgeSurgeEnvConfig
    )
    eval_env_cfg: PersistentTwoEdgeSurgeEvalEnvConfig = field(
        default_factory=PersistentTwoEdgeSurgeEvalEnvConfig
    )
    train_algo_cfg: PersistentTwoEdgeSurgeTrainAlgoConfig = field(
        default_factory=PersistentTwoEdgeSurgeTrainAlgoConfig
    )
    eval_algo_cfg: PersistentTwoEdgeSurgeEvalAlgoConfig = field(
        default_factory=PersistentTwoEdgeSurgeEvalAlgoConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=BASELINE_CHECKPOINT)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-fault-baseline",
            group="persistent_two_edge_surge",
            tags=["sumo", "4x4", "mappo", "persistent-two-edge", "continuous-surge", "west-to-east"],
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
