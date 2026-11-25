"""固定 checkpoint 采集 MultiWalker 评估轨迹窗口。"""

from __future__ import annotations

import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
from harl.utils.trans_tools import _t2n

REPO_ROOT = Path(__file__).resolve().parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_config = import_module("sources.new_arch.runs.260911.variable_n_curriculum_eval.config")
BASELINE_CHECKPOINT = getattr(_config, "BASELINE_CHECKPOINT")
RunConfig = getattr(_config, "RunConfig")


WINDOW = 100
STRIDE = 50
OUTPUT = Path("sources/new_arch/data/260911/variable_n_curriculum_eval")


def _act(runner: Any, obs: np.ndarray) -> np.ndarray:
    actions = []
    for agent_id, actor in enumerate(runner.actor):
        action, next_state = actor.act(obs[:, agent_id], runner.rnn_states[:, agent_id], runner.masks[:, agent_id], None, deterministic=True)
        runner.rnn_states[:, agent_id] = _t2n(next_state)
        actions.append(_t2n(action))
    return np.clip(np.stack(actions, axis=1), -1.0, 1.0)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig()
    cfg.wandb.enabled = False
    experiment = cfg.to_experiment()
    from mmarl_custom.customized_envs.multiwalker_transient_continuous_variable_n.entrypoint import EvalEntrypoint

    entrypoint = EvalEntrypoint(experiment, cfg.checkpoint)
    entrypoint._build_runner_with_checkpoint("eval", "trajectory_collection", str(BASELINE_CHECKPOINT))
    runner = cast(Any, entrypoint._runner)
    env = runner.eval_envs
    obs, _, _ = env.reset()
    obs = np.asarray(obs)
    runner.rnn_states = np.zeros((obs.shape[0], 9, runner.recurrent_n, runner.rnn_hidden_size), dtype=np.float32)
    runner.masks = np.ones((obs.shape[0], 9, 1), dtype=np.float32)
    rows: dict[str, list[np.ndarray]] = {k: [] for k in (
        "observations_full", "observations_self", "observations_radar",
        "observations_topology", "observations_context", "actions",
        "rewards", "terminated", "truncated")}
    meta: list[dict[str, int]] = []
    trajectories = [[] for _ in range(9)]
    actions_history = [[] for _ in range(9)]
    rewards_history = [[] for _ in range(9)]
    done_history: list[bool] = []
    for step in range(2000):
        action = _act(runner, obs)
        next_obs, _, reward, done, _, _ = env.step(action)
        next_obs = np.asarray(next_obs)
        for i in range(9):
            trajectories[i].append(obs[0, i].copy())
            actions_history[i].append(action[0, i].copy())
            rewards_history[i].append(float(np.asarray(reward)[0, i].reshape(-1)[0]))
        done_history.append(bool(np.asarray(done).reshape(-1)[0]))
        obs = next_obs
        if done_history[-1]:
            break
    length = len(done_history)
    for agent_id in range(9):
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
            rows["terminated"].append(np.asarray(done_history[start:end], dtype=np.bool_))
            rows["truncated"].append(np.zeros(WINDOW, dtype=np.bool_))
            meta.append({"agent_id": agent_id, "window_start": start, "window_end": end})
    with h5py.File(OUTPUT / "trajectory_windows.h5", "w") as file:
        for name, values in rows.items():
            if values:
                file.create_dataset(name, data=np.stack(values), compression="gzip", chunks=True)
    (OUTPUT / "metadata.json").write_text(json.dumps({"window": WINDOW, "stride": STRIDE, "episode_length": length, "checkpoint": str(BASELINE_CHECKPOINT), "training": False, "samples": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    runner.close()


if __name__ == "__main__":
    main()
