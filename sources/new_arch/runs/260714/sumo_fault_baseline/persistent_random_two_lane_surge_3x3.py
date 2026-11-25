"""3x3 SUMO 单路口动作故障场景：随机替换一个路口的动作，并持续加车。"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, ClassVar

import hydra
import numpy as np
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
PLAYBOOK_IMPL_ID = "custom.sumo.single_tls_random_action_fault_3x3"


@dataclass
class SingleTlsRandomActionFault3x3Params(BasePlaybookParams):
    """3x3 单路口动作故障参数。"""

    fault_enabled: bool = True
    faulty_ts_candidates: list[str] = field(
        default_factory=lambda: ["0", "1", "2", "3", "6", "7", "8"]
    )
    fault_start_step: int = 100
    surge_start_step: int = 200
    surge_end_step: int = 480
    continuous_rate: float = 2.0
    random_seed: int = 1


class SingleTlsRandomActionFault3x3Playbook(SumoBasePlaybook):
    """从指定步开始，把一个路口动作替换为随机动作，并在后半段持续加车。"""

    def __init__(
        self, name: str, params: SingleTlsRandomActionFault3x3Params | None = None
    ) -> None:
        super().__init__(name, params)
        seed = params.random_seed if params is not None else 1
        self._rng = random.Random(seed)
        self._faulty_agent_idx: int | None = None
        self._faulty_ts_id: str | None = None
        self._surge_attempted_total = 0
        self._fault_logged = False

    @property
    def _params(self) -> SingleTlsRandomActionFault3x3Params:
        if not isinstance(self.params, SingleTlsRandomActionFault3x3Params):
            raise TypeError(
                "SingleTlsRandomActionFault3x3Playbook 需要 SingleTlsRandomActionFault3x3Params"
            )
        return self.params

    def get_events(self) -> list[Any]:
        return []

    def on_reset(self, env: Any, ctx: dict[str, Any]) -> None:
        self._faulty_agent_idx = None
        self._faulty_ts_id = None
        self._surge_attempted_total = 0
        self._fault_logged = False

    def before_step(
        self, env: Any, actions: list[Any], ctx: dict[str, Any]
    ) -> None:
        effective_step = int(ctx.get("step", 0)) + 1
        params = self._params

        if params.fault_enabled:
            if self._faulty_agent_idx is None:
                self._faulty_agent_idx = self._resolve_faulty_agent_idx(env)

            if effective_step >= params.fault_start_step:
                self._replace_faulty_action(env, actions, effective_step)

        if params.surge_start_step <= effective_step < params.surge_end_step:
            self._inject_continuous_surge(env, effective_step)

    def _resolve_faulty_agent_idx(self, env: Any) -> int:
        ts_ids = list(getattr(env.root_env, "ts_ids", []))
        if not ts_ids:
            raise RuntimeError("SUMO root_env.ts_ids 不可用，无法定位故障路口")

        candidates = [
            ts_id for ts_id in self._params.faulty_ts_candidates if ts_id in ts_ids
        ]
        if not candidates:
            raise ValueError(
                f"故障候选路口 {self._params.faulty_ts_candidates!r} 与 ts_ids={ts_ids} 无交集"
            )

        self._faulty_ts_id = self._rng.choice(candidates)
        idx = ts_ids.index(self._faulty_ts_id)
        logger.info(
            "[SingleTlsRandomActionFault3x3] 本 episode 随机故障路口 ts_id=%s, agent_idx=%d, candidates=%s",
            self._faulty_ts_id,
            idx,
            candidates,
        )
        return idx

    def _replace_faulty_action(
        self, env: Any, actions: list[Any], effective_step: int
    ) -> None:
        if self._faulty_agent_idx is None:
            raise RuntimeError("故障 agent 索引尚未初始化")

        if self._faulty_ts_id is None:
            raise RuntimeError("故障路口尚未初始化")
        ts_id = self._faulty_ts_id
        traffic_signal = env.root_env.traffic_signals[ts_id]
        num_actions = int(getattr(traffic_signal, "num_green_phases", 4))
        replacement = self._rng.randrange(num_actions)

        action = actions[self._faulty_agent_idx]
        if hasattr(action, "shape") and getattr(action, "shape", ()):
            arr = np.asarray(action)
            arr[...] = replacement
            actions[self._faulty_agent_idx] = arr
        else:
            actions[self._faulty_agent_idx] = np.array([replacement], dtype=np.int64)

        if not self._fault_logged:
            logger.info(
                "[SingleTlsRandomActionFault3x3] Step %d 起故障生效: ts_id=%s, 动作空间=%d",
                effective_step,
                ts_id,
                num_actions,
            )
            self._fault_logged = True

        logger.debug(
            "[SingleTlsRandomActionFault3x3] Step %d: ts_id=%s 动作被替换为 %d",
            effective_step,
            ts_id,
            replacement,
        )

    def _inject_continuous_surge(self, env: Any, effective_step: int) -> None:
        params = self._params
        expected_total = int(
            (effective_step - params.surge_start_step + 1) * params.continuous_rate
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
            id_prefix=f"tls_fault_3x3_surge_{effective_step}",
            env=env,
        )
        logger.debug(
            "[SingleTlsRandomActionFault3x3] Step %d: 注入 %d/%d 辆",
            effective_step,
            added,
            count,
        )


PLAYBOOK_REGISTRY[PLAYBOOK_IMPL_ID] = SingleTlsRandomActionFault3x3Playbook


@dataclass
class SingleTlsRandomActionFault3x3EnvConfig(SumoTransientEnvConfig):
    """保持 3x3 baseline 兼容的单路口动作故障环境。"""

    net_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml"
    route_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/routes14000.rou.xml"
    num_seconds: int = 14_430
    delta_time: int = 30
    reward_fn: str = "pressure"
    extended_obs_enabled: bool = False
    transient_reward_enabled: bool = False
    continuous_rate: float = 2.0
    random_seed: int = 1
    fault_enabled: bool = True
    faulty_ts_candidates: list[str] = field(
        default_factory=lambda: ["0", "1", "2", "3", "6", "7", "8"]
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = [
            PlaybookSpec(
                name="single_tls_random_action_fault_3x3",
                impl_id=PLAYBOOK_IMPL_ID,
                params=SingleTlsRandomActionFault3x3Params(
                    continuous_rate=self.continuous_rate,
                    random_seed=self.random_seed,
                    fault_enabled=self.fault_enabled,
                    faulty_ts_candidates=list(self.faulty_ts_candidates),
                ),
            )
        ]


@dataclass
class SingleTlsRandomActionFault3x3EvalEnvConfig(SingleTlsRandomActionFault3x3EnvConfig):
    """训练同分布评估配置。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.eval_playbook_specs = list(self.playbook_specs)


@dataclass
class SingleTlsRandomActionFault3x3TrainAlgoConfig(SumoTransientTrainAlgoConfig):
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
class SingleTlsRandomActionFault3x3EvalAlgoConfig(SumoTransientEvalAlgoConfig):
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=1,
            eval_episodes=10,
        )
    )


@dataclass
class RunConfig(SumoTransientConfig):
    """从 3x3 MAPPO baseline 续训单路口动作故障场景。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    mode: RunMode = RunMode.TRAIN
    env_cfg: SingleTlsRandomActionFault3x3EnvConfig = field(
        default_factory=SingleTlsRandomActionFault3x3EnvConfig
    )
    eval_env_cfg: SingleTlsRandomActionFault3x3EvalEnvConfig = field(
        default_factory=SingleTlsRandomActionFault3x3EvalEnvConfig
    )
    train_algo_cfg: SingleTlsRandomActionFault3x3TrainAlgoConfig = field(
        default_factory=SingleTlsRandomActionFault3x3TrainAlgoConfig
    )
    eval_algo_cfg: SingleTlsRandomActionFault3x3EvalAlgoConfig = field(
        default_factory=SingleTlsRandomActionFault3x3EvalAlgoConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=BASELINE_CHECKPOINT)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-fault-baseline",
            group="single_tls_random_action_fault_3x3",
            tags=["sumo", "3x3", "mappo", "single-tls-fault", "continuous-surge"],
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
