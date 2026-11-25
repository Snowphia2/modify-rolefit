"""3x3 SUMO 轻中度场景：仅做西向东定向持续加车。"""

from __future__ import annotations

import xml.etree.ElementTree as ET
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
PLAYBOOK_IMPL_ID = "custom.sumo.directional_west_to_east_surge_3x3"
ROUTE_FILE_3X3 = "packages/SUMO/sumo_rl/nets/3x3grid/routes14000.rou.xml"
WEST_TO_EAST_EDGE_ROUTES: list[list[str]] | None = None


def _load_west_to_east_routes() -> list[list[str]]:
    """从原始 3x3 route 文件抽取合法的西向东路径。"""
    global WEST_TO_EAST_EDGE_ROUTES
    if WEST_TO_EAST_EDGE_ROUTES is not None:
        return WEST_TO_EAST_EDGE_ROUTES

    root = ET.parse(ROUTE_FILE_3X3).getroot()
    seen: set[tuple[str, ...]] = set()
    routes: list[list[str]] = []
    for vehicle in root.findall("vehicle"):
        route = vehicle.find("route")
        if route is None:
            continue
        edges = (route.get("edges") or "").split()
        if not edges:
            continue
        if not (edges[0].endswith("Wi") and edges[-1].endswith("Eo")):
            continue
        key = tuple(edges)
        if key in seen:
            continue
        seen.add(key)
        routes.append(list(edges))

    if not routes:
        raise RuntimeError("未能从 3x3 route 文件中提取到合法的西向东路径")

    WEST_TO_EAST_EDGE_ROUTES = routes
    return routes


@dataclass
class DirectionalWestToEastSurge3x3Params(BasePlaybookParams):
    """3x3 西向东定向持续加车参数。"""

    surge_start_step: int = 100
    surge_end_step: int = 480
    continuous_rate: float = 3.0
    route_prefix: str = "w2e_3x3"


class DirectionalWestToEastSurge3x3Playbook(SumoBasePlaybook):
    """注册 west-to-east 主走廊路线，并在窗口内持续注入对应车流。"""

    def __init__(
        self, name: str, params: DirectionalWestToEastSurge3x3Params | None = None
    ) -> None:
        super().__init__(name, params)
        self._surge_attempted_total = 0
        self._route_ids: list[str] | None = None

    @property
    def _params(self) -> DirectionalWestToEastSurge3x3Params:
        if not isinstance(self.params, DirectionalWestToEastSurge3x3Params):
            raise TypeError(
                "DirectionalWestToEastSurge3x3Playbook 需要 DirectionalWestToEastSurge3x3Params"
            )
        return self.params

    def get_events(self) -> list[Any]:
        return []

    def on_reset(self, env: Any, ctx: dict[str, Any]) -> None:
        self._surge_attempted_total = 0
        self._route_ids = self._ensure_route_ids(env)
        logger.info(
            "[DirectionalWestToEastSurge3x3] 本 episode 注册 west-to-east 主走廊 routes=%d",
            len(self._route_ids),
        )

    def after_step(
        self, env: Any, transition: dict[str, Any], ctx: dict[str, Any]
    ) -> None:
        params = self._params
        step = int(ctx.get("step", 0))
        if params.surge_start_step <= step < params.surge_end_step:
            self._inject_continuous_surge(env, step)

    def _ensure_route_ids(self, env: Any) -> list[str]:
        if self._route_ids is not None:
            return self._route_ids

        sumo = env.root_env.sumo
        edge_routes = _load_west_to_east_routes()
        route_ids: list[str] = []
        existing = set(sumo.route.getIDList())
        for idx, edges in enumerate(edge_routes):
            route_id = f"{self._params.route_prefix}_{idx}"
            if route_id not in existing:
                sumo.route.add(route_id, edges)
                existing.add(route_id)
            route_ids.append(route_id)
        self._route_ids = route_ids
        return route_ids

    def _inject_continuous_surge(self, env: Any, step: int) -> None:
        route_ids = self._ensure_route_ids(env)
        if not route_ids:
            logger.warning(
                "[DirectionalWestToEastSurge3x3] Step %d: 没有 west-to-east 主走廊路线，跳过注入",
                step,
            )
            return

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
            route_ids=route_ids,
            depart_lane="best",
            depart_speed="max",
            id_prefix=f"w2e_surge_{step}",
            env=env,
        )
        logger.debug(
            "[DirectionalWestToEastSurge3x3] Step %d: 注入 %d/%d 辆 west-to-east 车辆",
            step,
            added,
            count,
        )


PLAYBOOK_REGISTRY[PLAYBOOK_IMPL_ID] = DirectionalWestToEastSurge3x3Playbook


@dataclass
class DirectionalWestToEastSurge3x3EnvConfig(SumoTransientEnvConfig):
    """保持 3x3 baseline 兼容的纯车流训练环境。"""

    net_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml"
    route_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/routes14000.rou.xml"
    num_seconds: int = 14_430
    delta_time: int = 30
    reward_fn: str = "pressure"
    extended_obs_enabled: bool = False
    transient_reward_enabled: bool = False
    continuous_rate: float = 3.0

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = [
            PlaybookSpec(
                name="directional_west_to_east_surge_3x3",
                impl_id=PLAYBOOK_IMPL_ID,
                params=DirectionalWestToEastSurge3x3Params(
                    continuous_rate=self.continuous_rate,
                ),
            )
        ]


@dataclass
class DirectionalWestToEastSurge3x3EvalEnvConfig(
    DirectionalWestToEastSurge3x3EnvConfig
):
    """训练同分布评估配置。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.eval_playbook_specs = list(self.playbook_specs)


@dataclass
class DirectionalWestToEastSurge3x3TrainAlgoConfig(SumoTransientTrainAlgoConfig):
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
class DirectionalWestToEastSurge3x3EvalAlgoConfig(SumoTransientEvalAlgoConfig):
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=1,
            eval_episodes=10,
        )
    )


@dataclass
class RunConfig(SumoTransientConfig):
    """从 3x3 MAPPO baseline 续训纯西向东车流场景。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    mode: RunMode = RunMode.TRAIN
    env_cfg: DirectionalWestToEastSurge3x3EnvConfig = field(
        default_factory=DirectionalWestToEastSurge3x3EnvConfig
    )
    eval_env_cfg: DirectionalWestToEastSurge3x3EvalEnvConfig = field(
        default_factory=DirectionalWestToEastSurge3x3EvalEnvConfig
    )
    train_algo_cfg: DirectionalWestToEastSurge3x3TrainAlgoConfig = field(
        default_factory=DirectionalWestToEastSurge3x3TrainAlgoConfig
    )
    eval_algo_cfg: DirectionalWestToEastSurge3x3EvalAlgoConfig = field(
        default_factory=DirectionalWestToEastSurge3x3EvalAlgoConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=BASELINE_CHECKPOINT)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-fault-baseline",
            group="directional_west_to_east_surge_3x3",
            tags=["sumo", "3x3", "mappo", "west-to-east", "surge-only"],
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
