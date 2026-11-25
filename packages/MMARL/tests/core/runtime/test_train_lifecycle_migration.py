"""Train 生命周期迁移测试（对拍 + 单元）。"""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any

import numpy as np

from mmarl.framework.core.runtime.off_policy_base_runner import OffPolicyBaseRunner
from mmarl.framework.core.runtime.on_policy_base_runner import OnPolicyBaseRunner


class OnPolicyRunnerShim:
    pass


class OffPolicyRunnerShim:
    pass


def _dummy_harl_cfg() -> dict[str, Any]:
    return {"args": {}, "algo_args": {}, "env_args": {}}


class _LrDecayStub:
    def __init__(self, events: list[tuple[Any, ...]], name: str) -> None:
        self._events = events
        self._name = name

    def lr_decay(self, progress: int, total: int) -> None:
        self._events.append((self._name, progress, total))


class _OnPolicyLoggerStub:
    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        self._events = events
        self.eval_episode_rewards: np.ndarray = np.array([], dtype=np.float32)

    def info(self, message: str) -> None:
        self._events.append(("logger.info", message))

    def init(self, episodes: int) -> None:
        self._events.append(("logger.init", episodes))

    def episode_init(self, episode: int) -> None:
        self._events.append(("logger.episode_init", episode))

    def per_step(self, _data: Any) -> None:
        self._events.append(("logger.per_step",))

    def episode_log(
        self,
        _actor_train_infos: Any,
        _critic_train_info: Any,
        _actor_buffer: Any,
        _critic_buffer: Any,
    ) -> None:
        self._events.append(("logger.episode_log",))


class _OnPolicyEnvStub:
    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        self._events = events

    def step(self, _actions: np.ndarray) -> tuple[Any, ...]:
        self._events.append(("env.step",))
        obs = np.zeros((1, 2, 3), dtype=np.float32)
        share_obs = np.zeros((1, 2, 3), dtype=np.float32)
        rewards = np.ones((1, 2, 1), dtype=np.float32)
        dones = np.zeros((1, 2), dtype=bool)
        infos = [[{}]]
        available_actions = np.zeros((1, 2, 2), dtype=np.float32)
        return obs, share_obs, rewards, dones, infos, available_actions


class _OnPolicyRunnerStub:
    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.algo_args = {
            "train": {
                "num_env_steps": 12,
                "episode_length": 2,
                "n_rollout_threads": 1,
                "use_linear_lr_decay": True,
                "log_interval": 2,
                "eval_interval": 3,
            },
            "eval": {"use_eval": True},
        }
        self.best_eval: float | None = None
        self.eval_envs = object()
        self.num_agents = 2
        self.share_param = False
        self.actor = [
            _LrDecayStub(self.events, "actor0.lr_decay"),
            _LrDecayStub(self.events, "actor1.lr_decay"),
        ]
        self.critic = _LrDecayStub(self.events, "critic.lr_decay")
        self.logger = _OnPolicyLoggerStub(self.events)
        self.envs = _OnPolicyEnvStub(self.events)
        self.actor_buffer = [object(), object()]
        self.critic_buffer = object()

    def warmup(self) -> None:
        self.events.append(("warmup",))

    def prep_rollout(self) -> None:
        self.events.append(("prep_rollout",))

    def collect(self, step: int) -> tuple[np.ndarray, ...]:
        self.events.append(("collect", step))
        values = np.zeros((1, 1), dtype=np.float32)
        actions = np.zeros((1, 2, 1), dtype=np.float32)
        action_log_probs = np.zeros((1, 2, 1), dtype=np.float32)
        rnn_states = np.zeros((1, 2, 1, 1), dtype=np.float32)
        rnn_states_critic = np.zeros((1, 1, 1), dtype=np.float32)
        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, _data: Any) -> None:
        self.events.append(("insert",))

    def compute(self) -> None:
        self.events.append(("compute",))

    def prep_training(self) -> None:
        self.events.append(("prep_training",))

    def train(self) -> tuple[list[str], dict[str, int]]:
        self.events.append(("train",))
        return ["actor_info"], {"critic": 1}

    def after_update(self) -> None:
        self.events.append(("after_update",))

    def save(self) -> None:
        self.events.append(("save",))


def _legacy_on_policy_train(
    runner: _OnPolicyRunnerStub,
    eval_step_fn: Callable[[int], None],
) -> None:
    runner.logger.info("start running")
    runner.warmup()
    episodes = (
        int(runner.algo_args["train"]["num_env_steps"])
        // runner.algo_args["train"]["episode_length"]
        // runner.algo_args["train"]["n_rollout_threads"]
    )
    runner.logger.init(episodes)

    for episode in range(1, episodes + 1):
        if runner.algo_args["train"]["use_linear_lr_decay"]:
            if runner.share_param:
                runner.actor[0].lr_decay(episode, episodes)
            else:
                for agent_id in range(runner.num_agents):
                    runner.actor[agent_id].lr_decay(episode, episodes)
            runner.critic.lr_decay(episode, episodes)

        runner.logger.episode_init(episode)
        runner.prep_rollout()
        for step in range(runner.algo_args["train"]["episode_length"]):
            values, actions, action_log_probs, rnn_states, rnn_states_critic = runner.collect(step)
            obs, share_obs, rewards, dones, infos, available_actions = runner.envs.step(actions)
            data = (
                obs,
                share_obs,
                rewards,
                dones,
                infos,
                available_actions,
                values,
                actions,
                action_log_probs,
                rnn_states,
                rnn_states_critic,
            )
            runner.logger.per_step(data)
            runner.insert(data)

        runner.compute()
        runner.prep_training()
        actor_train_infos, critic_train_info = runner.train()
        if episode % runner.algo_args["train"]["log_interval"] == 0:
            runner.logger.episode_log(
                actor_train_infos,
                critic_train_info,
                runner.actor_buffer,
                runner.critic_buffer,
            )

        if episode % runner.algo_args["train"]["eval_interval"] == 0:
            if runner.algo_args["eval"]["use_eval"]:
                runner.prep_rollout()
                eval_step_fn(0)
                if runner.best_eval is None:
                    runner.best_eval = -1e9 + 7
                eval_result = float(np.mean(runner.logger.eval_episode_rewards))
                if eval_result > runner.best_eval:
                    runner.save()
                    runner.best_eval = eval_result
            else:
                runner.save()

        runner.after_update()


class _OffPolicyEnvStub:
    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        self._events = events

    def step(self, _actions: np.ndarray) -> tuple[Any, ...]:
        self._events.append(("env.step",))
        obs = np.zeros((1, 2, 3), dtype=np.float32)
        share_obs = np.zeros((1, 2, 3), dtype=np.float32)
        rewards = np.ones((1, 2, 1), dtype=np.float32)
        dones = np.zeros((1, 2), dtype=bool)
        infos = [[{}]]
        available_actions = np.ones((1, 2, 2), dtype=np.float32)
        return obs, share_obs, rewards, dones, infos, available_actions


class _OffPolicyBufferStub:
    @staticmethod
    def get_mean_rewards() -> float:
        return 0.25


class _OffPolicyRunnerStub:
    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.args = {
            "env": "dummy_env",
            "algo": "dummy_algo",
            "exp_name": "exp_train",
        }
        self.task_name = "dummy_task"
        self.algo_args = {
            "train": {
                "n_rollout_threads": 1,
                "num_env_steps": 8,
                "update_per_train": 1,
                "train_interval": 2,
                "use_linear_lr_decay": True,
                "eval_interval": 4,
                "warmup_steps": 2,
            },
            "eval": {"use_eval": True},
            "render": {"use_render": False},
        }
        self.best_eval: float | None = None
        self.latest_eval_avg = -1000.0
        self.num_agents = 2
        self.share_param = False
        self.actor = [
            _LrDecayStub(self.events, "actor0.lr_decay"),
            _LrDecayStub(self.events, "actor1.lr_decay"),
        ]
        self.critic = _LrDecayStub(self.events, "critic.lr_decay")
        self.envs = _OffPolicyEnvStub(self.events)
        self.buffer = _OffPolicyBufferStub()
        self.log_file = io.StringIO()
        self.train_episode_rewards = np.zeros(
            self.algo_args["train"]["n_rollout_threads"]
        )
        self.done_episodes_rewards: list[float] = []

    def warmup(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.events.append(("warmup",))
        obs = np.zeros((1, 2, 3), dtype=np.float32)
        share_obs = np.zeros((1, 2, 3), dtype=np.float32)
        available_actions = np.ones((1, 2, 2), dtype=np.float32)
        return obs, share_obs, available_actions

    def get_actions(
        self,
        obs: np.ndarray,
        available_actions: np.ndarray | None = None,
        add_random: bool = True,
    ) -> np.ndarray:
        assert available_actions is not None
        self.events.append(("get_actions", add_random, obs.shape))
        return np.zeros((obs.shape[0], obs.shape[1], 1), dtype=np.float32)

    def insert(self, _data: Any) -> None:
        self.events.append(("insert",))

    def train(self) -> None:
        self.events.append(("train",))

    def save(self) -> None:
        self.events.append(("save",))


def _legacy_off_policy_train(
    runner: _OffPolicyRunnerStub,
    eval_step_fn: Callable[[int], None],
) -> None:
    runner.train_episode_rewards = np.zeros(runner.algo_args["train"]["n_rollout_threads"])
    runner.done_episodes_rewards = []
    obs, share_obs, available_actions = runner.warmup()
    steps = runner.algo_args["train"]["num_env_steps"] // runner.algo_args["train"]["n_rollout_threads"]
    update_num = int(
        runner.algo_args["train"]["update_per_train"]
        * runner.algo_args["train"]["train_interval"]
    )

    for step in range(1, steps + 1):
        actions = runner.get_actions(obs, available_actions=available_actions, add_random=True)
        (
            new_obs,
            new_share_obs,
            rewards,
            dones,
            infos,
            new_available_actions,
        ) = runner.envs.step(actions)
        next_obs = new_obs.copy()
        next_share_obs = new_share_obs.copy()
        next_available_actions = new_available_actions.copy()
        data = (
            share_obs,
            obs.transpose(1, 0, 2),
            actions.transpose(1, 0, 2),
            available_actions.transpose(1, 0, 2)
            if len(np.array(available_actions).shape) == 3
            else None,
            rewards,
            dones,
            infos,
            next_share_obs,
            next_obs,
            next_available_actions.transpose(1, 0, 2)
            if len(np.array(available_actions).shape) == 3
            else None,
        )
        runner.insert(data)
        obs = new_obs
        share_obs = new_share_obs
        available_actions = new_available_actions

        if step % runner.algo_args["train"]["train_interval"] == 0:
            if runner.algo_args["train"]["use_linear_lr_decay"]:
                if runner.share_param:
                    runner.actor[0].lr_decay(step, steps)
                else:
                    for agent_id in range(runner.num_agents):
                        runner.actor[agent_id].lr_decay(step, steps)
                runner.critic.lr_decay(step, steps)
            for _ in range(update_num):
                runner.train()

        if step % runner.algo_args["train"]["eval_interval"] == 0:
            cur_step = (
                runner.algo_args["train"]["warmup_steps"]
                + step * runner.algo_args["train"]["n_rollout_threads"]
            )
            if runner.algo_args["eval"]["use_eval"]:
                eval_step_fn(cur_step)
                if runner.best_eval is None:
                    runner.best_eval = -10000
                eval_result = runner.latest_eval_avg
                if eval_result > runner.best_eval:
                    runner.save()
                    runner.best_eval = eval_result
            else:
                runner.save()


def test_on_policy_train_matches_legacy_trace() -> None:
    legacy_runner = _OnPolicyRunnerStub()
    migrated_runner = _OnPolicyRunnerStub()

    legacy_scores = iter([1.5, 1.0])
    migrated_scores = iter([1.5, 1.0])

    def _legacy_eval(step: int) -> None:
        score = next(legacy_scores)
        legacy_runner.events.append(("evaluate", step, score))
        legacy_runner.logger.eval_episode_rewards = np.array([score], dtype=np.float32)

    def _migrated_eval(mode: str, step: int = 0) -> None:
        score = next(migrated_scores)
        migrated_runner.events.append(("evaluate", mode, step, score))
        migrated_runner.logger.eval_episode_rewards = np.array([score], dtype=np.float32)

    _legacy_on_policy_train(legacy_runner, _legacy_eval)

    wrapper = OnPolicyBaseRunner(OnPolicyRunnerShim, _dummy_harl_cfg())
    wrapper._runner = migrated_runner
    wrapper._bootstrapped = True
    wrapper._closed = False
    wrapper.evaluate = _migrated_eval  # type: ignore[method-assign]
    wrapper.execute_train()

    migrated_events = [
        event if event[0] != "evaluate" else ("evaluate", event[2], event[3])
        for event in migrated_runner.events
    ]
    assert migrated_events == legacy_runner.events
    assert migrated_runner.best_eval == legacy_runner.best_eval


def test_off_policy_train_matches_legacy_trace() -> None:
    legacy_runner = _OffPolicyRunnerStub()
    migrated_runner = _OffPolicyRunnerStub()

    legacy_scores = iter([2.5, 1.5])
    migrated_scores = iter([2.5, 1.5])

    def _legacy_eval(step: int) -> None:
        score = next(legacy_scores)
        legacy_runner.events.append(("evaluate", step, score))
        legacy_runner.latest_eval_avg = score

    def _migrated_eval(mode: str, step: int = 0) -> float:
        score = next(migrated_scores)
        migrated_runner.events.append(("evaluate", mode, step, score))
        migrated_runner.latest_eval_avg = score
        return score

    _legacy_off_policy_train(legacy_runner, _legacy_eval)

    wrapper = OffPolicyBaseRunner(OffPolicyRunnerShim, _dummy_harl_cfg())
    wrapper._runner = migrated_runner
    wrapper._bootstrapped = True
    wrapper._closed = False
    wrapper.evaluate = _migrated_eval  # type: ignore[method-assign]
    wrapper.execute_train()

    migrated_events = [
        event if event[0] != "evaluate" else ("evaluate", event[2], event[3])
        for event in migrated_runner.events
    ]
    assert migrated_events == legacy_runner.events
    assert migrated_runner.best_eval == legacy_runner.best_eval


def test_train_helper_save_when_eval_disabled() -> None:
    runner = _OnPolicyRunnerStub()
    runner.algo_args["eval"]["use_eval"] = False

    wrapper = OnPolicyBaseRunner(OnPolicyRunnerShim, _dummy_harl_cfg())
    wrapper._runner = runner
    wrapper._bootstrapped = True
    wrapper._closed = False

    wrapper._train_maybe_eval_and_save(
        progress=3,
        eval_interval=3,
        use_eval=False,
    )

    assert ("save",) in runner.events
