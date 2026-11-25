"""3x3 SUMO 三工况场景：正常 -> 持续加车 -> 持续加车+随机路口延迟 -> 持续加车。"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, ClassVar

import hydra
import numpy as np
from hydra.core.config_store import ConfigStore

from common_logger import get_logger
from mmarl.framework.core import AlgoId
from mmarl.framework.core.configs.configs import CheckpointConfig, WandbConfig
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
    SumoTransientEvalEnvConfig,
    SumoTransientTrainAlgoConfig,
)


logger = get_logger(__name__)
BASELINE_CHECKPOINT = "/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models"
PLAYBOOK_IMPL_ID = "custom.sumo.stage_switch_fault_3x3"
DEFAULT_FAULTY_TS_IDS = ["0", "1", "2", "3", "6", "7", "8"]


@dataclass
class SumoStageSwitchScenarioParams(BasePlaybookParams):
    """三工况 stage-switch 场景参数。"""

    normal_end_step: int = 100
    surge_start_step: int = 100
    delay_start_step: int = 250
    delay_end_step: int = 400
    surge_end_step: int = 500
    continuous_rate: float = 15.0
    delay_steps: int = 2
    fault_trigger_interval: int = 10
    random_seed: int = 1
    faulty_ts_candidates: list[str] = field(
        default_factory=lambda: list(DEFAULT_FAULTY_TS_IDS)
    )


class SumoStageSwitchScenarioPlaybook(SumoBasePlaybook):
    """正常 -> 持续加车 -> 持续加车+随机路口延迟 -> 持续加车。"""

    def __init__(
        self,
        name: str,
        params: SumoStageSwitchScenarioParams | None = None,
    ) -> None:
        super().__init__(name, params)
        seed = params.random_seed if params is not None else 1
        self._rng = random.Random(seed)
        self._surge_attempted_total = 0
        self._action_history: dict[str, list[int]] = {}

    @property
    def _params(self) -> SumoStageSwitchScenarioParams:
        if not isinstance(self.params, SumoStageSwitchScenarioParams):
            raise TypeError(
                "SumoStageSwitchScenarioPlaybook 需要 SumoStageSwitchScenarioParams"
            )
        return self.params

    def get_events(self) -> list[Any]:
        return []

    def on_reset(self, env: Any, ctx: dict[str, Any]) -> None:
        self._surge_attempted_total = 0
        self._action_history = {}

    def before_step(self, env: Any, actions: list[Any], ctx: dict[str, Any]) -> None:
        step_idx = int(ctx.get("step", 0)) + 1
        params = self._params
        ts_ids = list(getattr(env.root_env, "ts_ids", []))
        if not ts_ids:
            raise RuntimeError("SUMO root_env.ts_ids 不可用，无法定位路口")

        current_actions = {
            ts_id: self._extract_action_value(actions[idx])
            for idx, ts_id in enumerate(ts_ids)
        }

        if params.surge_start_step <= step_idx < params.surge_end_step:
            self._inject_continuous_surge(env, step_idx)

        if params.delay_start_step <= step_idx < params.delay_end_step:
            interval = max(params.fault_trigger_interval, 1)
            if (step_idx - params.delay_start_step) % interval == 0:
                self._apply_delayed_action(actions, ts_ids, current_actions)

        self._record_action_history(current_actions)

    def _apply_delayed_action(
        self,
        actions: list[Any],
        ts_ids: list[str],
        current_actions: dict[str, int],
    ) -> None:
        candidates = [
            ts_id for ts_id in self._params.faulty_ts_candidates if ts_id in ts_ids
        ]
        if not candidates:
            return

        ts_id = self._rng.choice(candidates)
        agent_idx = ts_ids.index(ts_id)
        delayed_action = self._get_delayed_action(ts_id, current_actions[ts_id])
        self._set_action_value(actions, agent_idx, delayed_action)
        logger.debug(
            "[SumoStageSwitchScenario] 注入延迟动作: ts_id=%s agent_idx=%d delayed=%d",
            ts_id,
            agent_idx,
            delayed_action,
        )

    def _get_delayed_action(self, ts_id: str, fallback_action: int) -> int:
        history = self._action_history.get(ts_id, [])
        delay_steps = max(self._params.delay_steps, 1)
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
        if hasattr(action, "shape") and getattr(action, "shape", ()):
            return int(np.asarray(action).reshape(-1)[0])
        return int(action)

    def _set_action_value(
        self, actions: list[Any], agent_idx: int, replacement: int
    ) -> None:
        action = actions[agent_idx]
        if hasattr(action, "shape") and getattr(action, "shape", ()):
            arr = np.asarray(action)
            arr[...] = replacement
            actions[agent_idx] = arr
        else:
            actions[agent_idx] = np.array([replacement], dtype=np.int64)

    def _inject_continuous_surge(self, env: Any, step_idx: int) -> None:
        params = self._params
        expected_total = int(
            (step_idx - params.surge_start_step + 1) * params.continuous_rate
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
            id_prefix=f"stage_switch_surge_{step_idx}",
            env=env,
        )
        logger.debug(
            "[SumoStageSwitchScenario] Step %d: 注入 %d/%d 辆",
            step_idx,
            added,
            count,
        )


PLAYBOOK_REGISTRY[PLAYBOOK_IMPL_ID] = SumoStageSwitchScenarioPlaybook


@dataclass
class SumoStageSwitchScenario3x3EnvConfig(SumoTransientEnvConfig):
    """stage-switch 训练/通用环境配置。"""

    net_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml"
    route_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/routes14000.rou.xml"
    num_seconds: int = 15_030
    reward_fn: str = "pressure"
    delta_time: int = 30
    extended_obs_enabled: bool = False
    transient_reward_enabled: bool = False
    continuous_rate: float = 15.0
    delay_steps: int = 2
    fault_trigger_interval: int = 10
    normal_end_step: int = 100
    surge_start_step: int = 100
    delay_start_step: int = 250
    delay_end_step: int = 400
    random_seed: int = 1
    faulty_ts_candidates: list[str] = field(
        default_factory=lambda: list(DEFAULT_FAULTY_TS_IDS)
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = [
            PlaybookSpec(
                name="sumo_stage_switch_fault_3x3",
                impl_id=PLAYBOOK_IMPL_ID,
                params=SumoStageSwitchScenarioParams(
                    normal_end_step=self.normal_end_step,
                    surge_start_step=self.surge_start_step,
                    delay_start_step=self.delay_start_step,
                    delay_end_step=self.delay_end_step,
                    surge_end_step=self.max_cycles,
                    continuous_rate=self.continuous_rate,
                    delay_steps=self.delay_steps,
                    fault_trigger_interval=self.fault_trigger_interval,
                    random_seed=self.random_seed,
                    faulty_ts_candidates=list(self.faulty_ts_candidates),
                ),
            )
        ]


@dataclass
class SumoStageSwitchScenario3x3EvalEnvConfig(SumoTransientEvalEnvConfig):
    """stage-switch 评估环境配置。"""

    net_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml"
    route_file: str = "packages/SUMO/sumo_rl/nets/3x3grid/routes14000.rou.xml"
    num_seconds: int = 15_030
    reward_fn: str = "pressure"
    delta_time: int = 30
    extended_obs_enabled: bool = False
    transient_reward_enabled: bool = False
    continuous_rate: float = 15.0
    delay_steps: int = 2
    fault_trigger_interval: int = 10
    normal_end_step: int = 100
    surge_start_step: int = 100
    delay_start_step: int = 250
    delay_end_step: int = 400
    random_seed: int = 1
    faulty_ts_candidates: list[str] = field(
        default_factory=lambda: list(DEFAULT_FAULTY_TS_IDS)
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        self.num_seconds = 15_030
        self.max_cycles = (self.num_seconds // self.delta_time) - 1
        self.playbook_specs = [
            PlaybookSpec(
                name="sumo_stage_switch_fault_3x3",
                impl_id=PLAYBOOK_IMPL_ID,
                params=SumoStageSwitchScenarioParams(
                    normal_end_step=self.normal_end_step,
                    surge_start_step=self.surge_start_step,
                    delay_start_step=self.delay_start_step,
                    delay_end_step=self.delay_end_step,
                    surge_end_step=self.max_cycles,
                    continuous_rate=self.continuous_rate,
                    delay_steps=self.delay_steps,
                    fault_trigger_interval=self.fault_trigger_interval,
                    random_seed=self.random_seed,
                    faulty_ts_candidates=list(self.faulty_ts_candidates),
                ),
            )
        ]
        self.eval_playbook_specs = list(self.playbook_specs)


@dataclass
class RunConfig(SumoTransientConfig):
    """SUMO stage-switch 正式 run 配置。"""

    _algo_id: ClassVar = AlgoId.MAPPO
    mode: RunMode = RunMode.EVAL
    env_cfg: SumoStageSwitchScenario3x3EnvConfig = field(
        default_factory=SumoStageSwitchScenario3x3EnvConfig
    )
    eval_env_cfg: SumoStageSwitchScenario3x3EvalEnvConfig = field(
        default_factory=SumoStageSwitchScenario3x3EvalEnvConfig
    )
    train_algo_cfg: SumoTransientTrainAlgoConfig = field(
        default_factory=SumoTransientTrainAlgoConfig
    )
    eval_algo_cfg: SumoTransientEvalAlgoConfig = field(
        default_factory=SumoTransientEvalAlgoConfig
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(path=BASELINE_CHECKPOINT)
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=False,
            project="mmarl-sumo-stage-switch",
            group="sumo_fault_stage_switch_3x3",
            tags=["sumo", "3x3", "stage-switch", "fault", "surge"],
            sync_tensorboard=False,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    SumoTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
