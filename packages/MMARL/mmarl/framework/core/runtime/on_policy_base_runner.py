"""MMARL On-Policy BaseRunner（Bootstrap 完全抽取版）。"""

from __future__ import annotations

import time
from typing import Any, Type

import numpy as np
import torch
from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
from harl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP
from harl.common.buffers.on_policy_critic_buffer_fp import OnPolicyCriticBufferFP
from harl.common.valuenorm import ValueNorm
from harl.algorithms.critics.v_critic import VCritic
from harl.envs import LOGGER_REGISTRY
from harl.utils.trans_tools import _t2n

from mmarl.framework.core.runtime.base_runner import BaseRunner, EvalMode, RunnerMode
from mmarl.framework.core.runtime.plugins.optional.render import RenderStepContext


class OnPolicyBaseRunner(BaseRunner):
    """MMARL On-Policy 运行编排器。"""

    def __init__(self, runner_cls: Type[Any], harl_cfg: dict[str, Any]) -> None:
        super().__init__(runner_cls, harl_cfg)

    def _resolve_num_agents(self, resolved_num_agents: int | None) -> int:
        return resolved_num_agents or 3

    def _bootstrap_seed_device(self) -> None:
        super()._bootstrap_seed_device()
        runner = self.harl_runner

        runner.hidden_sizes = runner.algo_args["model"]["hidden_sizes"]
        runner.rnn_hidden_size = runner.hidden_sizes[-1]
        runner.recurrent_n = runner.algo_args["model"]["recurrent_n"]
        runner.action_aggregation = runner.algo_args["algo"]["action_aggregation"]

    def _bootstrap_envs(self) -> None:
        super()._bootstrap_envs()
        self.harl_runner._render_collector = None

    def _bootstrap_algo_components(self) -> None:
        """Bootstrap 算法组件阶段（从 HARL __init__ 抽取）。"""
        runner = self.harl_runner

        if runner.algo_args["render"]["use_render"] is False:
            runner.actor_buffer = []
            for agent_id in range(runner.num_agents):
                actor_buffer = OnPolicyActorBuffer(
                    {**runner.algo_args["train"], **runner.algo_args["model"]},
                    runner.envs.observation_space[agent_id],
                    runner.envs.action_space[agent_id],
                )
                runner.actor_buffer.append(actor_buffer)

            share_observation_space = runner.envs.share_observation_space[0]
            runner.critic = self.create_critic(share_observation_space)

            if runner.state_type == "EP":
                runner.critic_buffer = OnPolicyCriticBufferEP(
                    {
                        **runner.algo_args["train"],
                        **runner.algo_args["model"],
                        **runner.algo_args["algo"],
                    },
                    share_observation_space,
                )
            elif runner.state_type == "FP":
                runner.critic_buffer = OnPolicyCriticBufferFP(
                    {
                        **runner.algo_args["train"],
                        **runner.algo_args["model"],
                        **runner.algo_args["algo"],
                    },
                    share_observation_space,
                    runner.num_agents,
                )
            else:
                raise NotImplementedError

            runner.value_normalizer = self.create_value_normalizer()

            runner.logger = LOGGER_REGISTRY[runner.args["env"]](
                runner.args,
                runner.algo_args,
                runner.env_args,
                runner.num_agents,
                runner.writter,
                runner.run_dir,
            )

        if runner.algo_args["train"].get("model_dir", None) is not None:
            runner.restore()

    def create_critic(self, observation_space: Any) -> Any:
        """在统一初始化与恢复流程中构造 critic。"""
        runner = self.harl_runner
        return VCritic({**runner.algo_args['model'], **runner.algo_args['algo']},
                       observation_space, device=runner.device)

    def create_value_normalizer(self) -> Any:
        """返回集中统计量；独立学习器可由各 critic 自行管理。"""
        runner = self.harl_runner
        return ValueNorm(1, device=runner.device) if runner.algo_args['train']['use_valuenorm'] else None

    def execute(self, mode: RunnerMode, *args: Any, **kwargs: Any) -> Any:
        self.bootstrap()

        if mode == "train":
            return self.execute_train()
        if mode == "eval":
            return self.evaluate("standard", step=kwargs.get("step", 0))
        if mode == "eval_once":
            return self.evaluate("once", step=kwargs.get("step", 0))
        if mode == "eval_every":
            return self.evaluate("sync", step=kwargs.get("step", 0))
        if mode == "render":
            return self.execute_render(kwargs.get("render_mode", "human"))

        raise ValueError(f"Unknown mode: {mode}")

    def _render_init_runtime(self, render_mode: str) -> dict[str, Any]:
        return {
            "render_mode": render_mode,
            "render_rgb_array": [],
            "rewards_arr": [],
            "episode_rgb_array": [],
            "episode_rewards": 0.0,
            "episode_steps": 0,
            "eval_obs": None,
            "eval_available_actions": None,
            "eval_rnn_states": None,
            "eval_masks": None,
        }

    def _render_on_episode_start(
        self, runtime: dict[str, Any], episode_idx: int
    ) -> None:
        runner = self.harl_runner
        collector = getattr(runner, "_render_collector", None)
        if collector is not None:
            collector.on_episode_start(runner.envs, episode_idx)

        runtime["episode_rgb_array"] = []
        runtime["episode_rewards"] = 0.0
        runtime["episode_steps"] = 0

        eval_obs, _, eval_available_actions = runner.envs.reset()
        if runner.manual_expand_dims:
            eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
            if eval_available_actions is not None:
                eval_available_actions = np.expand_dims(
                    np.array(eval_available_actions), axis=0
                )
        runtime["eval_obs"] = eval_obs
        runtime["eval_available_actions"] = eval_available_actions
        runtime["eval_rnn_states"] = np.zeros(
            (
                runner.env_num,
                runner.num_agents,
                runner.recurrent_n,
                runner.rnn_hidden_size,
            ),
            dtype=np.float32,
        )
        runtime["eval_masks"] = np.ones(
            (runner.env_num, runner.num_agents, 1),
            dtype=np.float32,
        )

    def _render_step(
        self,
        runtime: dict[str, Any],
        episode_idx: int,
        step_idx: int,
        render_mode: str,
    ) -> dict[str, Any]:
        runner = self.harl_runner
        eval_obs = runtime["eval_obs"]
        eval_available_actions = runtime["eval_available_actions"]
        eval_rnn_states = runtime["eval_rnn_states"]
        eval_masks = runtime["eval_masks"]

        eval_actions_collector = []
        for agent_id in range(runner.num_agents):
            eval_actions, temp_rnn_state = runner.actor[agent_id].act(
                eval_obs[:, agent_id],
                eval_rnn_states[:, agent_id],
                eval_masks[:, agent_id],
                eval_available_actions[:, agent_id]
                if eval_available_actions is not None
                and eval_available_actions[0] is not None
                else None,
                deterministic=True,
            )
            eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
            eval_actions_collector.append(_t2n(eval_actions))

        eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

        if runner.manual_expand_dims:
            (
                next_obs,
                _,
                eval_rewards,
                eval_dones,
                _,
                next_available_actions,
            ) = runner.envs.step(eval_actions[0])
            rewards_value = float(np.asarray(eval_rewards[0][0]).reshape(-1)[0])
            next_obs = np.expand_dims(np.array(next_obs), axis=0)
            if next_available_actions is not None:
                next_available_actions = np.expand_dims(
                    np.array(next_available_actions),
                    axis=0,
                )
            done = bool(eval_dones[0])
            step_actions = eval_actions[0]
        else:
            (
                next_obs,
                _,
                eval_rewards,
                eval_dones,
                _,
                next_available_actions,
            ) = runner.envs.step(eval_actions)
            rewards_value = float(np.asarray(eval_rewards[0][0][0]).reshape(-1)[0])
            done = bool(eval_dones[0][0])
            step_actions = eval_actions

        runtime["episode_rewards"] += rewards_value
        runtime["episode_steps"] += 1
        runtime["eval_obs"] = next_obs
        runtime["eval_available_actions"] = next_available_actions
        runtime["eval_rnn_states"] = eval_rnn_states
        runtime["eval_masks"] = eval_masks

        if runner.manual_render:
            if render_mode == "rgb_array":
                runtime["episode_rgb_array"].append(runner.envs.render())
            else:
                runner.envs.render()

        collector = getattr(runner, "_render_collector", None)
        if collector is not None:
            collector.on_step(
                RenderStepContext(
                    env=runner.envs,
                    observations=runtime["eval_obs"],
                    rewards=eval_rewards,
                    dones=eval_dones,
                    infos=None,
                    actions=step_actions,
                    episode_idx=episode_idx,
                    step_idx=step_idx,
                )
            )

        if runner.manual_delay:
            time.sleep(0.1)

        return {"done": done}

    def _render_on_episode_end(
        self,
        runtime: dict[str, Any],
        episode_idx: int,
        step_idx: int,
        step_result: Any,
    ) -> None:
        runner = self.harl_runner
        runner.logger.info(
            "total reward of this episode: %s, %s",
            runtime["episode_rewards"],
            runtime["episode_steps"],
        )
        if runner.manual_expand_dims and runtime["episode_steps"] < 500:
            runner.logger.warning(
                "Episode %d terminate early: %d",
                episode_idx,
                runtime["episode_steps"],
            )

        collector = getattr(runner, "_render_collector", None)
        if collector is not None:
            collector.on_episode_end(runner.envs, episode_idx)

        runtime["render_rgb_array"].append(runtime["episode_rgb_array"])
        runtime["rewards_arr"].append(runtime["episode_rewards"])

    def _render_collect_outputs(self, runtime: dict[str, Any], render_mode: str) -> Any:
        runner = self.harl_runner

        if "smac" in runner.args["env"]:
            if "v2" in runner.args["env"]:
                runner.envs.env.save_replay()
            else:
                runner.envs.save_replay()

        if render_mode != "rgb_array":
            return None

        extra_data: dict[str, Any] = {}
        collector = getattr(runner, "_render_collector", None)
        if collector is not None:
            extra_data = collector.get_results()

        return runtime["render_rgb_array"], runtime["rewards_arr"], extra_data

    def _render_parallel(self, render_mode: str) -> Any:
        runner = self.harl_runner
        total_episodes = runner.algo_args["render"]["render_episodes"]
        n_batches = (total_episodes + runner.env_num - 1) // runner.env_num

        runner.logger.info(
            "Parallel render: %d episodes, %d envs, %d batches",
            total_episodes,
            runner.env_num,
            n_batches,
        )

        all_rgb_arrays: list[Any] = []
        all_rewards: list[float] = []
        episode_counter = 0

        for _batch_idx in range(n_batches):
            remaining = total_episodes - episode_counter
            batch_size = min(runner.env_num, remaining)

            batch_frames, batch_rewards = self._render_parallel_batch(
                render_mode,
                episode_counter,
            )
            all_rgb_arrays.extend(batch_frames[:batch_size])
            all_rewards.extend(batch_rewards[:batch_size])
            episode_counter += batch_size

        if "smac" in runner.args["env"]:
            if "v2" in runner.args["env"]:
                runner.envs.env.save_replay()
            else:
                runner.envs.save_replay()

        if render_mode != "rgb_array":
            return None

        extra_data: dict[str, Any] = {}
        collector = getattr(runner, "_render_collector", None)
        if collector is not None:
            extra_data = collector.get_results()

        return all_rgb_arrays, all_rewards, extra_data

    def _render_parallel_batch(
        self,
        render_mode: str,
        episode_offset: int,
    ) -> tuple[list[list[Any]], list[float]]:
        runner = self.harl_runner
        eval_obs, _, eval_available_actions = runner.envs.reset()

        eval_rnn_states = np.zeros(
            (
                runner.env_num,
                runner.num_agents,
                runner.recurrent_n,
                runner.rnn_hidden_size,
            ),
            dtype=np.float32,
        )
        eval_masks = np.ones((runner.env_num, runner.num_agents, 1), dtype=np.float32)

        episode_frames: list[list[Any]] = [[] for _ in range(runner.env_num)]
        episode_rewards = [0.0 for _ in range(runner.env_num)]
        done_flags = [False] * runner.env_num
        step_counts = [0] * runner.env_num

        collector = getattr(runner, "_render_collector", None)
        if collector is not None:
            for env_idx in range(runner.env_num):
                collector.on_episode_start(runner.envs, episode_offset + env_idx)

        while not all(done_flags):
            eval_actions_collector = []
            for agent_id in range(runner.num_agents):
                eval_actions, temp_rnn_state = runner.actor[agent_id].act(
                    eval_obs[:, agent_id],
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    eval_available_actions[:, agent_id]
                    if eval_available_actions[0] is not None
                    else None,
                    deterministic=True,
                )
                eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                eval_actions_collector.append(_t2n(eval_actions))

            eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)
            (
                eval_obs,
                _,
                eval_rewards,
                eval_dones,
                _,
                eval_available_actions,
            ) = runner.envs.step(eval_actions)

            if render_mode == "rgb_array" and runner.manual_render:
                frames = runner.envs.get_images()  # type: ignore[union-attr]
                for env_idx in range(runner.env_num):
                    if not done_flags[env_idx]:
                        episode_frames[env_idx].append(frames[env_idx])
                        episode_rewards[env_idx] += float(eval_rewards[env_idx][0][0])
                        step_counts[env_idx] += 1
            elif not done_flags[0]:
                runner.envs.render()

            for env_idx in range(runner.env_num):
                if not done_flags[env_idx] and np.all(eval_dones[env_idx]):
                    done_flags[env_idx] = True
                    episode_idx = episode_offset + env_idx
                    runner.logger.info(
                        "Episode %d done: reward=%.2f, steps=%d",
                        episode_idx,
                        episode_rewards[env_idx],
                        step_counts[env_idx],
                    )
                    if collector is not None:
                        collector.on_episode_end(runner.envs, episode_idx)

            for env_idx in range(runner.env_num):
                if done_flags[env_idx]:
                    eval_rnn_states[env_idx] = np.zeros(
                        (runner.num_agents, runner.recurrent_n, runner.rnn_hidden_size),
                        dtype=np.float32,
                    )
                    eval_masks[env_idx] = np.zeros(
                        (runner.num_agents, 1), dtype=np.float32
                    )

        return episode_frames, episode_rewards

    def _algo_update_once(self) -> tuple[Any, Any]:
        """单次算法更新（MA/HA 子类差异保留在 HARL train() 内）。"""
        runner = self.harl_runner
        return runner.train()

    def execute_train(self) -> None:
        """On-policy 训练主循环（语义对齐 HARL run）。"""
        runner = self.harl_runner
        assert runner.eval_envs is not None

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
                self._train_apply_linear_lr_decay(episode, episodes)

            runner.logger.episode_init(episode)

            runner.prep_rollout()
            for step in range(runner.algo_args["train"]["episode_length"]):
                (
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                ) = runner.collect(step)
                (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                ) = runner.envs.step(actions)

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
            actor_train_infos, critic_train_info = self._algo_update_once()

            if episode % runner.algo_args["train"]["log_interval"] == 0:
                runner.logger.episode_log(
                    actor_train_infos,
                    critic_train_info,
                    runner.actor_buffer,
                    runner.critic_buffer,
                )

            def _eval_fn() -> float:
                self.evaluate("standard", step=0)
                return float(np.mean(runner.logger.eval_episode_rewards))

            self._train_maybe_eval_and_save(
                progress=episode,
                eval_interval=runner.algo_args["train"]["eval_interval"],
                use_eval=runner.algo_args["eval"]["use_eval"],
                pre_eval_fn=runner.prep_rollout,
                eval_fn=_eval_fn,
                best_init=-1e9 + 7,
                on_new_best_fn=lambda _score: print("New Best Reward! Saving..."),
            )

            runner.after_update()

    def _eval_init_runtime(self, mode: EvalMode, step: int) -> dict[str, Any]:
        runner = self.harl_runner
        assert runner.eval_envs is not None
        runner.logger.eval_init()

        eval_obs, eval_share_obs, eval_available_actions = runner.eval_envs.reset()
        n_threads = runner.algo_args["eval"]["n_eval_rollout_threads"]

        return {
            "step": step,
            "eval_obs": eval_obs,
            "eval_share_obs": eval_share_obs,
            "eval_available_actions": eval_available_actions,
            "eval_rnn_states": np.zeros(
                (
                    n_threads,
                    runner.num_agents,
                    runner.recurrent_n,
                    runner.rnn_hidden_size,
                ),
                dtype=np.float32,
            ),
            "eval_masks": np.ones((n_threads, runner.num_agents, 1), dtype=np.float32),
            "eval_episode": 0,
            "thread_done_flags": [False] * n_threads,
            "round_done_flags": [False] * n_threads,
            "episode_counts": [0] * n_threads,
            "n_threads": n_threads,
            "eval_episodes_per_thread": runner.algo_args["eval"]["eval_episodes"],
        }

    def _eval_step_kernel(
        self, mode: EvalMode, runtime: dict[str, Any]
    ) -> dict[str, Any]:
        runner = self.harl_runner
        eval_obs = runtime["eval_obs"]
        eval_rnn_states = runtime["eval_rnn_states"]
        eval_masks = runtime["eval_masks"]
        eval_available_actions = runtime["eval_available_actions"]

        eval_actions_collector = []
        with torch.no_grad():
            for agent_id in range(runner.num_agents):
                eval_actions, temp_rnn_state = runner.actor[agent_id].act(
                    eval_obs[:, agent_id],
                    eval_rnn_states[:, agent_id],
                    eval_masks[:, agent_id],
                    eval_available_actions[:, agent_id]
                    if eval_available_actions[0] is not None
                    else None,
                    deterministic=True,
                )
                eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                eval_actions_collector.append(_t2n(eval_actions))

        eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

        assert runner.eval_envs is not None
        (
            eval_obs,
            eval_share_obs,
            eval_rewards,
            eval_dones,
            eval_infos,
            eval_available_actions,
        ) = runner.eval_envs.step(eval_actions)

        runtime["eval_obs"] = eval_obs
        runtime["eval_share_obs"] = eval_share_obs
        runtime["eval_available_actions"] = eval_available_actions
        runtime["eval_rnn_states"] = eval_rnn_states
        runtime["eval_masks"] = eval_masks

        return {
            "eval_data": (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ),
            "eval_dones": eval_dones,
        }

    def _eval_stats_kernel(
        self,
        mode: EvalMode,
        runtime: dict[str, Any],
        step_data: dict[str, Any] | None,
        done_env: np.ndarray | None,
        phase: str,
    ) -> Any:
        runner = self.harl_runner

        if phase == "finish":
            if mode == "standard":
                eval_episode = runtime["eval_episode"]
            elif mode == "once":
                eval_episode = sum(runtime["thread_done_flags"])
            else:
                eval_episode = sum(runtime["episode_counts"])
            runner.logger.eval_log(eval_episode)
            return None

        if step_data is None or done_env is None:
            raise RuntimeError("step 阶段需要 step_data 和 done_env")

        eval_data = step_data["eval_data"]
        eval_dones_env = done_env

        if mode == "sync":
            active_mask = [not done for done in runtime["round_done_flags"]]
            runner.logger.eval_per_step(eval_data, active_mask=active_mask)
        else:
            runner.logger.eval_per_step(eval_data)

        runtime["eval_rnn_states"][eval_dones_env] = np.zeros(
            (
                (eval_dones_env).sum(),
                runner.num_agents,
                runner.recurrent_n,
                runner.rnn_hidden_size,
            ),
            dtype=np.float32,
        )
        runtime["eval_masks"] = np.ones(
            (
                runner.algo_args["eval"]["n_eval_rollout_threads"],
                runner.num_agents,
                1,
            ),
            dtype=np.float32,
        )
        runtime["eval_masks"][eval_dones_env] = np.zeros(
            ((eval_dones_env).sum(), runner.num_agents, 1),
            dtype=np.float32,
        )

        should_stop = False
        n_threads = runtime["n_threads"]
        if mode == "standard":
            for eval_i in range(n_threads):
                if eval_dones_env[eval_i]:
                    runtime["eval_episode"] += 1
                    runner.logger.eval_thread_done(eval_i)
            should_stop = (
                runtime["eval_episode"] >= runner.algo_args["eval"]["eval_episodes"]
            )
        elif mode == "once":
            for eval_i in range(n_threads):
                if eval_dones_env[eval_i] and not runtime["thread_done_flags"][eval_i]:
                    runtime["thread_done_flags"][eval_i] = True
                    runtime["eval_episode"] += 1
                    runner.logger.eval_thread_done(eval_i)
            should_stop = all(runtime["thread_done_flags"])
        else:
            for eval_i in range(n_threads):
                if eval_dones_env[eval_i] and not runtime["round_done_flags"][eval_i]:
                    runtime["round_done_flags"][eval_i] = True

            if all(runtime["round_done_flags"]):
                for eval_i in range(n_threads):
                    runtime["episode_counts"][eval_i] += 1
                    runner.logger.eval_thread_done(eval_i)
                should_stop = all(
                    count >= runtime["eval_episodes_per_thread"]
                    for count in runtime["episode_counts"]
                )
                if not should_stop:
                    runtime["round_done_flags"] = [False] * n_threads

        return {"should_stop": should_stop}
