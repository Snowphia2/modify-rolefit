"""3x3 SUMO 第三工况：周期性单步延迟路口扰动，并叠加高强度持续加车。"""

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
PLAYBOOK_IMPL_ID = "custom.sumo.rotating_tls_fault_surge_3x3"


@dataclass
class RotatingTlsFaultSurge3x3Params(BasePlaybookParams):
    """3x3 周期性单步延迟路口扰动参数。"""

    fault_enabled: bool = True
    faulty_ts_candidates: list[str] = field(
        default_factory=lambda: ["0", "1", "2", "3", "6", "7", "8"]
    )
    fault_start_step: int = 30
    fault_trigger_interval: int = 30
    delay_steps: int = 2
    surge_start_step: int = 200
    surge_end_step: int = 480
    continuous_rate: float = 15.0
    random_seed: int = 1


class RotatingTlsFaultSurge3x3Playbook(SumoBasePlaybook):
    """每隔固定步数随机挑一个路口，仅在当步施加一次动作延迟。"""

    def __init__(
        self, name: str, params: RotatingTlsFaultSurge3x3Params | None = None
    ) -> None:
        super().__init__(name, params)
        seed = params.random_seed if params is not None else 1
        self._rng = random.Random(seed)
        self._triggered_ts_id: str | None = None
        self._surge_attempted_total = 0
        self._action_history: dict[str, list[int]] = {}

    @property
    def _params(self) -> RotatingTlsFaultSurge3x3Params:
        if not isinstance(self.params, RotatingTlsFaultSurge3x3Params):
            raise TypeError(
                "RotatingTlsFaultSurge3x3Playbook 需要 RotatingTlsFaultSurge3x3Params"
            )
        return self.params

    def get_events(self) -> list[Any]:
        return []

    def on_reset(self, env: Any, ctx: dict[str, Any]) -> None:
        self._triggered_ts_id = None
        self._surge_attempted_total = 0
        self._action_history = {}

    def before_step(
        self, env: Any, actions: list[Any], ctx: dict[str, Any]
    ) -> None:
        effective_step = int(ctx.get("step", 0)) + 1
        params = self._params
        ts_ids = list(getattr(env.root_env, "ts_ids", []))
        if not ts_ids:
            raise RuntimeError("SUMO root_env.ts_ids 不可用，无法定位路口")

        current_actions = {
            ts_id: self._extract_action_value(actions[idx])
            for idx, ts_id in enumerate(ts_ids)
        }

        if params.fault_enabled and self._should_trigger_fault(effective_step):
            self._apply_delayed_action(env, actions, ts_ids, current_actions, effective_step)

        self._record_action_history(current_actions)

        if params.surge_start_step <= effective_step < params.surge_end_step:
            self._inject_continuous_surge(env, effective_step)

    def _should_trigger_fault(self, effective_step: int) -> bool:
        params = self._params
        if effective_step < params.fault_start_step:
            return False
        return (effective_step - params.fault_start_step) % params.fault_trigger_interval == 0

    def _apply_delayed_action(
        self,
        env: Any,
        actions: list[Any],
        ts_ids: list[str],
        current_actions: dict[str, int],
        effective_step: int,
    ) -> None:
        params = self._params
        candidates = [ts_id for ts_id in params.faulty_ts_candidates if ts_id in ts_ids]
        if not candidates:
            raise ValueError(
                f"故障候选路口 {params.faulty_ts_candidates!r} 与 ts_ids={ts_ids} 无交集"
            )

        ts_id = self._rng.choice(candidates)
        agent_idx = ts_ids.index(ts_id)
        delayed_action = self._get_delayed_action(ts_id, current_actions[ts_id])
        self._set_action_value(actions, agent_idx, delayed_action)
        self._triggered_ts_id = ts_id
        logger.info(
            "[RotatingTlsFaultSurge3x3] Step %d: 触发单步延迟 ts_id=%s, agent_idx=%d, delayed_action=%d",
            effective_step,
            ts_id,
            agent_idx,
            delayed_action,
        )

    def _get_delayed_action(self, ts_id: str, fallback_action: int) -> int:
        history = self._action_history.get(ts_id, [])
        delay_steps = self._params.delay_steps
        if len(history) < delay_steps:
            return fallback_action
        return history[-delay_steps]

    def _record_action_history(self, current_actions: dict[str, int]) -> None:
        max_history = max(self._params.delay_steps, 1) + 1
        for ts_id, action_value in current_actions.items():
            history = self._action_history.setdefault(ts_id, [])
            history.append(action_value)
            if len(history) > max_history:
                del history[:-max_history]

    def _extract_action_value(self, action: Any) -> int:
        if hasattr(action, "shape") and getattr(action, "shape", ()):  # numpy array
            arr = np.asarray(action)
            return int(arr.reshape(-1)[0])
        return int(action)

    def _set_action_value(self, actions: list[Any], agent_idx: int, replacement: int) -> None:
        action = actions[agent_idx]
        if hasattr(action, "shape") and getattr(action, "shape", ()):
            arr = np.asarray(action)
            arr[...] = replacement
            actions[agent_idx] = arr
        else:
            actions[agent_idx] = np.array([replacement], dtype=np.int64)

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
            id_prefix=f"rotating_tls_fault_3x3_surge_{effective_step}",
            env=env,
        )
        logger.debug(
            "[RotatingTlsFaultSurge3x3] Step %d: 注入 %d/%d 辆",
            effective_step,
            added,
            count,
        )


PLAYBOOK_REGISTRY[PLAYBOOK_IMPL_ID] = RotatingTlsFaultSurge3x3Playbook


@dataclass
class RotatingTlsFaultSurge3x3EnvConfig(SumoTransientEnvConfig):
    """保持 3x3 baseline 兼容的第三工况环境。"""

    net_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml"
    route_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/routes14000.rou.xml"
    num_seconds: int = 14_430
    delta_time: int = 30
    reward_fn: str = "pressure"
    extended_obs_enabled: bool = False
    transient_reward_enabled: bool = False
    continuous_rate: float = 15.0
    random_seed: int = 1
    fault_enabled: bool = True
    faulty_ts_candidates: list[str] = field(
        default_factory=lambda: ["0", "1", "2", "3", "6", "7", "8"]
    )
    fault_start_step: int = 30
    fault_trigger_interval: int = 30
    delay_steps: int = 2
    surge_start_step: int = 200
    surge_end_step: int = 480

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = [
            PlaybookSpec(
                name="rotating_tls_fault_surge_3x3",
                impl_id=PLAYBOOK_IMPL_ID,
                params=RotatingTlsFaultSurge3x3Params(
                    continuous_rate=self.continuous_rate,
                    random_seed=self.random_seed,
                    fault_enabled=self.fault_enabled,
                    faulty_ts_candidates=list(self.faulty_ts_candidates),
                    fault_start_step=self.fault_start_step,
                    fault_trigger_interval=self.fault_trigger_interval,
                    delay_steps=self.delay_steps,
                    surge_start_step=self.surge_start_step,
                    surge_end_step=self.surge_end_step,
                ),
            )
        ]


@dataclass
class RotatingTlsFaultSurge3x3EvalEnvConfig(RotatingTlsFaultSurge3x3EnvConfig):
    """训练同分布评估配置。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.eval_playbook_specs = list(self.playbook_specs)


@dataclass
class RotatingTlsFaultSurge3x3TrainAlgoConfig(SumoTransientTrainAlgoConfig):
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
class RotatingTlsFaultSurge3x3EvalAlgoConfig(SumoTransientEvalAlgoConfig):
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=1,
            eval_episodes=10,
        )
    )


@dataclass
class RunConfig(SumoTransientConfig):
    """从 3x3 MAPPO baseline 续训第三工况场景。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    mode: RunMode = RunMode.TRAIN
    env_cfg: RotatingTlsFaultSurge3x3EnvConfig = field(
        default_factory=RotatingTlsFaultSurge3x3EnvConfig
    )
    eval_env_cfg: RotatingTlsFaultSurge3x3EvalEnvConfig = field(
        default_factory=RotatingTlsFaultSurge3x3EvalEnvConfig
    )
    train_algo_cfg: RotatingTlsFaultSurge3x3TrainAlgoConfig = field(
        default_factory=RotatingTlsFaultSurge3x3TrainAlgoConfig
    )
    eval_algo_cfg: RotatingTlsFaultSurge3x3EvalAlgoConfig = field(
        default_factory=RotatingTlsFaultSurge3x3EvalAlgoConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=BASELINE_CHECKPOINT)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-fault-baseline",
            group="rotating_tls_fault_surge_3x3",
            tags=["sumo", "3x3", "mappo", "rotating-tls-fault", "surge15"],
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
