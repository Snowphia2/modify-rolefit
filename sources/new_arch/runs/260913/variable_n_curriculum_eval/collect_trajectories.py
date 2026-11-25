"""固定 checkpoint 采集 MultiWalker 评估轨迹窗口。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path
from typing import Any, cast
from dataclasses import dataclass

import h5py
import numpy as np
from harl.utils.trans_tools import _t2n

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_config = import_module("sources.new_arch.runs.260913.variable_n_curriculum_eval.config")
BASELINE_CHECKPOINT = getattr(_config, "BASELINE_CHECKPOINT")
RunConfig = getattr(_config, "RunConfig")


WINDOW = 100
STRIDE = 50
MAX_STEPS = 2000
OUTPUT_ROOT = Path("sources/new_arch/data/260913/variable_n_curriculum_eval")
RUN_TIMESTAMP = datetime.now().strftime("%y%m%d_%H%M%S")
OUTPUT = OUTPUT_ROOT / RUN_TIMESTAMP
DEFAULT_CONDITIONS = ("weight:1.0", "outage:4")
N_WALKERS = 9

@dataclass(frozen=True)
class Condition:
    condition_id: int
    condition_type: str
    value: float | int
    target_agent: int | None = None

    @property
    def directory_name(self) -> str:
        return f"weight_{self.value:g}" if self.condition_type == "weight" else f"outage_walker{self.target_agent}"

    def entry(self) -> Any:
        from mmarl_custom.customized_envs.multiwalker_transient_continuous.overrides.continuous_grid_playbook import ContinuousGridEntry
        return ContinuousGridEntry(weight_ratio=float(self.value) if self.condition_type == "weight" else None, outage_walker_idx=self.target_agent, outage_reduction=0.8 if self.condition_type == "outage" else None)

def parse_condition(raw: str, condition_id: int) -> Condition:
    try:
        kind, value = raw.split(":", 1)
    except ValueError as exc:
        raise ValueError(f"条件必须是 weight:x 或 outage:i，收到 {raw!r}") from exc
    if kind == "weight":
        weight = float(value)
        if not 0.2 <= weight <= 2.0:
            raise ValueError(f"weight 必须在 [0.2, 2.0] 内，收到 {weight}")
        return Condition(condition_id, kind, weight)
    if kind == "outage":
        walker = int(value)
        if not 0 <= walker < N_WALKERS:
            raise ValueError(f"outage walker 必须在 [0, {N_WALKERS - 1}] 内")
        return Condition(condition_id, kind, walker, walker)
    raise ValueError(f"未知条件类型 {kind!r}，只能是 weight 或 outage")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    parser.add_argument("--episodes-per-condition", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    return parser.parse_args()


def _act(runner: Any, obs: np.ndarray) -> np.ndarray:
    actions = []
    for agent_id, actor in enumerate(runner.actor):
        action, next_state = actor.act(obs[:, agent_id], runner.rnn_states[:, agent_id], runner.masks[:, agent_id], None, deterministic=True)
        runner.rnn_states[:, agent_id] = _t2n(next_state)
        actions.append(_t2n(action))
    return np.clip(np.stack(actions, axis=1), -1.0, 1.0)


def _phase(step: int) -> str:
    if 200 <= step < 700 or 1200 <= step < 1700:
        return "disturbed"
    if 700 <= step < 1200 or step >= 1700:
        return "recovery"
    return "normal"


def _new_runner(seed: int, condition: Condition) -> Any:
    cfg = RunConfig()
    cfg.wandb.enabled = False
    cfg.eval_algo_cfg.seed.seed = seed
    cfg.eval_env_cfg.eval_playbook_specs[0].params.explicit_entries = [condition.entry()]
    experiment = cfg.to_experiment()
    from mmarl_custom.customized_envs.multiwalker_transient_continuous_variable_n.entrypoint import EvalEntrypoint
    entrypoint = EvalEntrypoint(experiment, cfg.checkpoint)
    entrypoint._build_runner_with_checkpoint("eval", "trajectory_collection", str(BASELINE_CHECKPOINT))
    return cast(Any, entrypoint._runner)


def _collect_episode(runner: Any) -> tuple[dict[str, list[np.ndarray]], int, float]:
    obs, _, _ = runner.eval_envs.reset()
    obs = np.asarray(obs)
    runner.rnn_states = np.zeros((obs.shape[0], N_WALKERS, runner.recurrent_n, runner.rnn_hidden_size), dtype=np.float32)
    runner.masks = np.ones((obs.shape[0], N_WALKERS, 1), dtype=np.float32)
    names = ("observations_full", "observations_self", "observations_radar", "observations_topology", "observations_context", "actions", "rewards", "terminated", "truncated")
    rows: dict[str, list[np.ndarray]] = {name: [] for name in names}
    trajectories = [[] for _ in range(N_WALKERS)]
    actions_history = [[] for _ in range(N_WALKERS)]
    rewards_history = [[] for _ in range(N_WALKERS)]
    terminated: list[bool] = []
    truncated: list[bool] = []
    for step in range(MAX_STEPS):
        action = _act(runner, obs)
        next_obs, _, reward, done, _, _ = runner.eval_envs.step(action)
        reward_array = np.asarray(reward)
        done_flag = bool(np.asarray(done).reshape(-1)[0])
        truncated_flag = step == MAX_STEPS - 1 and not done_flag
        for agent_id in range(N_WALKERS):
            trajectories[agent_id].append(obs[0, agent_id].copy())
            actions_history[agent_id].append(action[0, agent_id].copy())
            rewards_history[agent_id].append(float(reward_array[0, agent_id].reshape(-1)[0]))
        terminated.append(done_flag)
        truncated.append(truncated_flag)
        obs = np.asarray(next_obs)
        if done_flag or truncated_flag:
            break
    length = len(terminated)
    team_reward = float(np.asarray(rewards_history, dtype=np.float32).sum())
    for agent_id in range(N_WALKERS):
        for start in range(0, max(0, length - WINDOW + 1), STRIDE):
            end = start + WINDOW
            full = np.asarray(trajectories[agent_id][start:end], dtype=np.float32)
            rows["observations_full"].append(full)
            rows["observations_self"].append(full[:, :14])
            rows["observations_radar"].append(full[:, 14:24])
            rows["observations_topology"].append(full[:, 24:31])
            rows["observations_context"].append(full[:, 31:44])
            rows["actions"].append(np.asarray(actions_history[agent_id][start:end], dtype=np.float32))
            rows["rewards"].append(np.asarray(rewards_history[agent_id][start:end], dtype=np.float32))
            rows["terminated"].append(np.asarray(terminated[start:end], dtype=np.bool_))
            rows["truncated"].append(np.asarray(truncated[start:end], dtype=np.bool_))
    return rows, length, team_reward


def _save_condition(condition: Condition, rows: dict[str, list[np.ndarray]], metadata: list[dict[str, Any]]) -> None:
    output = OUTPUT / condition.directory_name
    output.mkdir(parents=True, exist_ok=True)
    with h5py.File(output / "trajectory_windows.h5", "w") as file:
        for name, values in rows.items():
            if values:
                file.create_dataset(name, data=np.stack(values), compression="gzip", chunks=True)
    payload = {"window": WINDOW, "stride": STRIDE, "run_timestamp": RUN_TIMESTAMP, "checkpoint": str(BASELINE_CHECKPOINT), "training": False, "condition": {"condition_id": condition.condition_id, "condition_type": condition.condition_type, "condition_value": condition.value, "target_agent": condition.target_agent, "outage_reduction": 0.8 if condition.condition_type == "outage" else None}, "samples": metadata}
    (output / "metadata.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.episodes_per_condition < 1 or not args.seeds:
        raise ValueError("episodes-per-condition 和 seeds 必须为正")
    conditions = [parse_condition(raw, index) for index, raw in enumerate(args.conditions)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    names = ("observations_full", "observations_self", "observations_radar", "observations_topology", "observations_context", "actions", "rewards", "terminated", "truncated")
    for condition in conditions:
        rows: dict[str, list[np.ndarray]] = {name: [] for name in names}
        metadata: list[dict[str, Any]] = []
        for seed in args.seeds:
            runner = _new_runner(seed, condition)
            try:
                for episode_id in range(args.episodes_per_condition):
                    episode_rows, episode_length, team_reward = _collect_episode(runner)
                    for name, values in episode_rows.items():
                        rows[name].extend(values)
                    for agent_id in range(N_WALKERS):
                        for window_id, start in enumerate(range(0, max(0, episode_length - WINDOW + 1), STRIDE)):
                            metadata.append({"condition_id": condition.condition_id, "condition_type": condition.condition_type, "condition_value": condition.value, "target_agent": condition.target_agent, "outage_reduction": 0.8 if condition.condition_type == "outage" else None, "seed": seed, "episode_id": episode_id, "agent_id": agent_id, "window_id": window_id, "window_start": start, "window_end": start + WINDOW, "episode_length": episode_length, "phase": _phase(start), "team_reward": team_reward, "checkpoint": str(BASELINE_CHECKPOINT)})
            finally:
                runner.close()
        _save_condition(condition, rows, metadata)
        print(f"已保存 {condition.directory_name}: {len(metadata)} 个窗口")


if __name__ == "__main__":
    main()
