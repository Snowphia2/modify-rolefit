"""Eval 生命周期迁移测试。"""

from __future__ import annotations

import io
import sys
import types
from typing import Any

import numpy as np
import pytest
import torch

from mmarl.framework.core.runtime.off_policy_base_runner import OffPolicyBaseRunner
from mmarl.framework.core.runtime.on_policy_base_runner import OnPolicyBaseRunner


class _OnPolicyActorStub:
    def act(
        self,
        obs: np.ndarray,
        _rnn_state: np.ndarray,
        _mask: np.ndarray,
        _available_actions: np.ndarray | None,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert deterministic is True
        n_threads = obs.shape[0]
        actions = torch.zeros((n_threads, 1), dtype=torch.float32)
        next_rnn = torch.zeros((n_threads, 1, 4), dtype=torch.float32)
        return actions, next_rnn


class _OnPolicyEvalEnvStub:
    def __init__(self, n_threads: int, n_agents: int):
        self.n_threads = n_threads
        self.n_agents = n_agents

    def reset(self):
        obs = np.zeros((self.n_threads, self.n_agents, 3), dtype=np.float32)
        share_obs = np.zeros((self.n_threads, self.n_agents, 3), dtype=np.float32)
        available_actions = np.zeros((self.n_threads, self.n_agents, 2), dtype=np.float32)
        return obs, share_obs, available_actions

    def step(self, _actions: np.ndarray):
        obs = np.zeros((self.n_threads, self.n_agents, 3), dtype=np.float32)
        share_obs = np.zeros((self.n_threads, self.n_agents, 3), dtype=np.float32)
        rewards = np.ones((self.n_threads, self.n_agents, 1), dtype=np.float32)
        dones = np.ones((self.n_threads, self.n_agents), dtype=bool)
        infos = [[{}] for _ in range(self.n_threads)]
        available_actions = np.zeros((self.n_threads, self.n_agents, 2), dtype=np.float32)
        return obs, share_obs, rewards, dones, infos, available_actions


class _OnPolicyLoggerStub:
    def __init__(self) -> None:
        self.per_step_masks: list[list[bool] | None] = []
        self.thread_done: list[int] = []
        self.eval_log_episode: int | None = None
        self.init_called = False

    def eval_init(self) -> None:
        self.init_called = True

    def eval_per_step(self, _eval_data: Any, active_mask: list[bool] | None = None) -> None:
        self.per_step_masks.append(active_mask)

    def eval_thread_done(self, tid: int) -> None:
        self.thread_done.append(tid)

    def eval_log(self, eval_episode: int) -> None:
        self.eval_log_episode = eval_episode


class _OnPolicyRunnerStub:
    def __init__(self) -> None:
        n_threads = 2
        n_agents = 2
        self.algo_args = {"eval": {"n_eval_rollout_threads": n_threads, "eval_episodes": 1}}
        self.num_agents = n_agents
        self.recurrent_n = 1
        self.rnn_hidden_size = 4
        self.eval_envs = _OnPolicyEvalEnvStub(n_threads, n_agents)
        self.actor = [_OnPolicyActorStub() for _ in range(n_agents)]
        self.logger = _OnPolicyLoggerStub()


class _OffPolicyEvalEnvStub:
    def __init__(self, n_threads: int, n_agents: int):
        self.n_threads = n_threads
        self.n_agents = n_agents

    def reset(self):
        obs = np.zeros((self.n_threads, self.n_agents, 3), dtype=np.float32)
        share_obs = np.zeros((self.n_threads, self.n_agents, 3), dtype=np.float32)
        available_actions = np.zeros((self.n_threads, self.n_agents, 2), dtype=np.float32)
        return obs, share_obs, available_actions

    def step(self, _actions: np.ndarray):
        obs = np.zeros((self.n_threads, self.n_agents, 3), dtype=np.float32)
        share_obs = np.zeros((self.n_threads, self.n_agents, 3), dtype=np.float32)
        rewards = np.ones((self.n_threads, self.n_agents, 1), dtype=np.float32)
        dones = np.ones((self.n_threads, self.n_agents), dtype=bool)
        infos = [[{}] for _ in range(self.n_threads)]
        available_actions = np.zeros((self.n_threads, self.n_agents, 2), dtype=np.float32)
        return obs, share_obs, rewards, dones, infos, available_actions


class _OffPolicyEvalLoggerStub:
    def __init__(self) -> None:
        self.episode = -1
        self.per_step_masks: list[list[bool] | None] = []
        self.thread_done: list[int] = []
        self.eval_log_episode: int | None = None
        self.init_called = False

    def eval_init(self) -> None:
        self.init_called = True

    def eval_per_step(self, _eval_data: Any, active_mask: list[bool] | None = None) -> None:
        self.per_step_masks.append(active_mask)

    def eval_thread_done(self, tid: int) -> None:
        self.thread_done.append(tid)

    def eval_log(self, eval_episode: int) -> None:
        self.eval_log_episode = eval_episode


class _WriterStub:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []

    def add_scalar(self, name: str, value: float, step: int) -> None:
        self.scalars.append((name, value, step))


class _OffPolicyRunnerStub:
    def __init__(self) -> None:
        n_threads = 2
        n_agents = 2
        self.args = {"env": "dummy_env"}
        self.algo_args = {"eval": {"n_eval_rollout_threads": n_threads, "eval_episodes": 1}}
        self.num_agents = n_agents
        self.eval_envs = _OffPolicyEvalEnvStub(n_threads, n_agents)
        self.eval_logger = _OffPolicyEvalLoggerStub()
        self.log_file = io.StringIO()
        self.writter = _WriterStub()
        self.latest_eval_avg = -1.0

    def get_actions(
        self,
        obs: np.ndarray,
        available_actions: np.ndarray | None = None,
        add_random: bool = False,
    ) -> np.ndarray:
        assert add_random is False
        assert available_actions is not None
        return np.zeros((obs.shape[0], obs.shape[1], 1), dtype=np.float32)


class OnPolicyRunnerShim:
    pass


class OffPolicyRunnerShim:
    pass


def _dummy_harl_cfg() -> dict[str, Any]:
    return {"args": {}, "algo_args": {}, "env_args": {}}


def test_on_policy_sync_eval_uses_unified_lifecycle() -> None:
    wrapper = OnPolicyBaseRunner(OnPolicyRunnerShim, _dummy_harl_cfg())
    runner = _OnPolicyRunnerStub()
    wrapper._runner = runner
    wrapper._bootstrapped = True
    wrapper._closed = False

    wrapper.evaluate("sync", step=0)

    assert runner.logger.init_called is True
    assert runner.logger.per_step_masks == [[True, True]]
    assert runner.logger.thread_done == [0, 1]
    assert runner.logger.eval_log_episode == 2


def test_off_policy_once_eval_uses_unified_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    wandb_calls: list[dict[str, Any]] = []

    wandb_stub = types.ModuleType("wandb")

    def _log(payload: dict[str, Any]) -> None:
        wandb_calls.append(payload)

    wandb_stub.log = _log  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", wandb_stub)

    wrapper = OffPolicyBaseRunner(OffPolicyRunnerShim, _dummy_harl_cfg())
    runner = _OffPolicyRunnerStub()
    wrapper._runner = runner
    wrapper._bootstrapped = True
    wrapper._closed = False

    wrapper.evaluate("once", step=7)

    assert runner.eval_logger.init_called is True
    assert runner.eval_logger.per_step_masks == [[True, True]]
    assert runner.eval_logger.thread_done == [0, 1]
    assert runner.eval_logger.eval_log_episode == 2
    assert runner.latest_eval_avg > 0
    assert any(name == "eval_once_average_episode_rewards" for name, _, _ in runner.writter.scalars)
    assert any(name == "eval_once_average_episode_length" for name, _, _ in runner.writter.scalars)
    assert runner.log_file.getvalue().startswith("7,")
    assert wandb_calls and "eval_once_average_episode_rewards" in wandb_calls[0]
