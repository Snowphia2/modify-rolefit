"""MMARL Off-Policy BaseRunner（Bootstrap 完全抽取版）。"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Type

import numpy as np
import torch
from harl.algorithms.critics import CRITIC_REGISTRY
from harl.common.buffers.off_policy_buffer_ep import OffPolicyBufferEP
from harl.common.buffers.off_policy_buffer_fp import OffPolicyBufferFP
from harl.common.valuenorm import ValueNorm
from harl.envs import LOGGER_REGISTRY
from harl.utils.configs_tools import get_task_name

from mmarl.framework.core.runtime.base_runner import BaseRunner, EvalMode, RunnerMode


class OffPolicyBaseRunner(BaseRunner):
    """MMARL Off-Policy 运行编排器。"""

    def __init__(self, runner_cls: Type[Any], harl_cfg: dict[str, Any]) -> None:
        super().__init__(runner_cls, harl_cfg)

    def _resolve_num_agents(self, resolved_num_agents: int | None) -> int:
        if resolved_num_agents is None:
            raise AssertionError("num_agents is None")
        return resolved_num_agents

    def _bootstrap_seed_device(self) -> None:
        super()._bootstrap_seed_device()
        runner = self.harl_runner

        runner.latest_eval_avg = -1000
        runner.eval_episode_lens = []
        runner.eval_episode_angles = []
        runner.episode_xs = []

        if "policy_freq" in runner.algo_args["algo"]:
            runner.policy_freq = runner.algo_args["algo"]["policy_freq"]
        else:
            runner.policy_freq = 1

        runner.task_name = get_task_name(runner.args["env"], runner.env_args)

    def _bootstrap_dirs_and_snapshot(self) -> None:
        super()._bootstrap_dirs_and_snapshot()
        runner = self.harl_runner

        if runner.algo_args["render"]["use_render"]:
            return

        progress_file = Path(runner.run_dir) / "progress.txt"
        runner.log_file = progress_file.open("w", encoding="utf-8")

    def _bootstrap_envs(self) -> None:
        super()._bootstrap_envs()
        runner = self.harl_runner

        if not runner.algo_args["render"]["use_render"]:
            runner.eval_logger = LOGGER_REGISTRY[runner.args["env"]](
                runner.args,
                runner.algo_args,
                runner.env_args,
                runner.num_agents,
                runner.writter,
                runner.run_dir,
            )

        runner.agent_deaths = np.zeros(
            (runner.algo_args["train"]["n_rollout_threads"], runner.num_agents, 1)
        )

        runner.action_spaces = runner.envs.action_space
        for agent_id in range(runner.num_agents):
            runner.action_spaces[agent_id].seed(
                runner.algo_args["seed"]["seed"] + agent_id + 1
            )

    def _bootstrap_algo_components(self) -> None:
        """Bootstrap 算法组件阶段（从 HARL __init__ 抽取）。"""
        runner = self.harl_runner

        if not runner.algo_args["render"]["use_render"]:
            runner.critic = CRITIC_REGISTRY[runner.args["algo"]](
                {
                    **runner.algo_args["train"],
                    **runner.algo_args["model"],
                    **runner.algo_args["algo"],
                },
                runner.envs.share_observation_space[0],
                runner.envs.action_space,
                runner.num_agents,
                runner.state_type,
                device=runner.device,
            )
            if runner.state_type == "EP":
                runner.buffer = OffPolicyBufferEP(
                    {
                        **runner.algo_args["train"],
                        **runner.algo_args["model"],
                        **runner.algo_args["algo"],
                    },
                    runner.envs.share_observation_space[0],
                    runner.num_agents,
                    runner.envs.observation_space,
                    runner.envs.action_space,
                )
            elif runner.state_type == "FP":
                runner.buffer = OffPolicyBufferFP(
                    {
                        **runner.algo_args["train"],
                        **runner.algo_args["model"],
                        **runner.algo_args["algo"],
                    },
                    runner.envs.share_observation_space[0],
                    runner.num_agents,
                    runner.envs.observation_space,
                    runner.envs.action_space,
                )
            else:
                raise NotImplementedError

        if (
            "use_valuenorm" in runner.algo_args["train"].keys()
            and runner.algo_args["train"]["use_valuenorm"]
        ):
            runner.value_normalizer = ValueNorm(1, device=runner.device)
        else:
            runner.value_normalizer = None

        if runner.algo_args["train"]["model_dir"] is not None:
            runner.restore()

        runner.total_it = 0

        if (
            "auto_alpha" in runner.algo_args["algo"].keys()
            and runner.algo_args["algo"]["auto_alpha"]
        ):
            runner.target_entropy = []
            for agent_id in range(runner.num_agents):
                if runner.envs.action_space[agent_id].__class__.__name__ == "Box":
                    runner.target_entropy.append(
                        -np.prod(runner.envs.action_space[agent_id].shape)
                    )
                else:
                    runner.target_entropy.append(
                        -0.98
                        * np.log(
                            1.0 / np.prod(runner.envs.action_space[agent_id].shape)
                        )
                    )
            runner.log_alpha = []
            runner.alpha_optimizer = []
            runner.alpha = []
            for _ in range(runner.num_agents):
                log_alpha = torch.zeros(1, requires_grad=True, device=runner.device)
                runner.log_alpha.append(log_alpha)
                runner.alpha_optimizer.append(
                    torch.optim.Adam(
                        [log_alpha], lr=runner.algo_args["algo"]["alpha_lr"]
                    )
                )
                runner.alpha.append(torch.exp(log_alpha.detach()))
        elif "alpha" in runner.algo_args["algo"].keys():
            runner.alpha = [runner.algo_args["algo"]["alpha"]] * runner.num_agents

    def _algo_update_once(self) -> None:
        """单次算法更新（MA/HA 子类差异保留在 HARL train() 内）。"""
        self.harl_runner.train()

    def execute_train(self) -> None:
        """Off-policy 训练主循环（语义对齐 HARL run）。"""
        runner = self.harl_runner
        assert runner.num_agents is not None, "num_agents is None"
        assert runner.envs is not None, "envs is None"

        if runner.algo_args["render"]["use_render"]:
            runner.render()
            return

        runner.train_episode_rewards = np.zeros(runner.algo_args["train"]["n_rollout_threads"])
        runner.done_episodes_rewards = []

        print("start warmup")
        obs, share_obs, available_actions = runner.warmup()
        print("finish warmup, start training")

        steps = (
            runner.algo_args["train"]["num_env_steps"]
            // runner.algo_args["train"]["n_rollout_threads"]
        )
        update_num = int(
            runner.algo_args["train"]["update_per_train"]
            * runner.algo_args["train"]["train_interval"]
        )

        for step in range(1, steps + 1):
            actions = runner.get_actions(
                obs,
                available_actions=available_actions,
                add_random=True,
            )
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
                    self._train_apply_linear_lr_decay(step, steps)
                for _ in range(update_num):
                    self._algo_update_once()

            cur_step = (
                runner.algo_args["train"]["warmup_steps"]
                + step * runner.algo_args["train"]["n_rollout_threads"]
            )

            def _pre_eval_fn() -> None:
                print(
                    f"Env {runner.args['env']} Task {runner.task_name} Algo {runner.args['algo']} "
                    f"Exp {runner.args['exp_name']} Evaluation at step {cur_step} / "
                    f"{runner.algo_args['train']['num_env_steps']}:"
                )

            def _eval_fn() -> float:
                self.evaluate("standard", step=cur_step)
                return float(runner.latest_eval_avg)

            def _pre_save_fn() -> None:
                print(
                    f"Env {runner.args['env']} Task {runner.task_name} Algo {runner.args['algo']} "
                    f"Exp {runner.args['exp_name']} Step {cur_step} / "
                    f"{runner.algo_args['train']['num_env_steps']}, average step reward in "
                    f"buffer: {runner.buffer.get_mean_rewards()}.\n"
                )
                if len(runner.done_episodes_rewards) > 0:
                    aver_episode_rewards = np.mean(runner.done_episodes_rewards)
                    print(
                        "Some episodes done, average episode reward is {}.\n".format(
                            aver_episode_rewards
                        )
                    )
                    runner.log_file.write(
                        ",".join(map(str, [cur_step, aver_episode_rewards])) + "\n"
                    )
                    runner.log_file.flush()
                    runner.done_episodes_rewards = []

            self._train_maybe_eval_and_save(
                progress=step,
                eval_interval=runner.algo_args["train"]["eval_interval"],
                use_eval=runner.algo_args["eval"]["use_eval"],
                pre_eval_fn=_pre_eval_fn,
                eval_fn=_eval_fn,
                pre_save_fn=_pre_save_fn,
                best_init=-10000,
                on_new_best_fn=lambda score: print(f"New best eval {score}"),
            )

    def _eval_init_runtime(self, mode: EvalMode, step: int) -> dict[str, Any]:
        runner = self.harl_runner
        assert runner.eval_envs is not None

        n_threads = runner.algo_args["eval"]["n_eval_rollout_threads"]
        eval_obs, eval_share_obs, eval_available_actions = runner.eval_envs.reset()

        if hasattr(runner, "eval_logger"):
            runner.eval_logger.episode = 0
            runner.eval_logger.eval_init()

        runner.sumo_system_total_waiting_time = []
        runner.sumo_system_total_waiting_time_new = []
        runner.sumo_max_system_total_waiting_time = [-1e9 + 7 for _ in range(n_threads)]

        runner.mapdn_percentage_of_v_out_of_control = []
        runner.mapdn_percentage_of_lower_than_lower_v = []
        runner.mapdn_percentage_of_higher_than_upper_v = []
        runner.mapdn_totally_controllable_ratio = []
        runner.mapdn_average_voltage_deviation = []
        runner.mapdn_average_voltage = []
        runner.mapdn_max_voltage_drop_deviation = []
        runner.mapdn_max_voltage_rise_deviation = []
        runner.mapdn_total_line_loss = []
        runner.mapdn_q_loss = []
        runner.mapdn_destroy = []
        runner.mapdn_sum_rewards = []

        runner.mw_angles = [[] for _ in range(n_threads)]
        runner.mw_package_x = []
        runner.mw_delta_angles = []
        runner.mw_max_angles = [-1e9 + 7 for _ in range(n_threads)]
        runner.mw_max_delta_angles = [-1e9 + 7 for _ in range(n_threads)]
        runner.mw_angle_data_new = []
        runner.mw_delta_angle_new = []

        runner.llm_token_usage = []
        runner.llm_time_usage = []

        return {
            "mode": mode,
            "step": step,
            "n_threads": n_threads,
            "eval_obs": eval_obs,
            "eval_share_obs": eval_share_obs,
            "eval_available_actions": eval_available_actions,
            "cur_step": 0,
            "eval_episode_rewards": [[] for _ in range(n_threads)],
            "one_episode_rewards": [[] for _ in range(n_threads)],
            "eval_episode": 0,
            "eval_battles_won": 0,
            "eval_score_cnt": 0,
            "episode_lens": [],
            "episode_xs": [],
            "episode_angles": [[] for _ in range(n_threads)],
            "one_episode_len": np.zeros(n_threads, dtype=np.int32),
            "thread_done_flags": [False] * n_threads,
            "round_done_flags": [False] * n_threads,
            "episode_counts": [0] * n_threads,
            "eval_episodes_per_thread": runner.algo_args["eval"]["eval_episodes"],
        }

    def _eval_step_kernel(self, mode: EvalMode, runtime: dict[str, Any]) -> dict[str, Any]:
        runner = self.harl_runner
        assert runner.eval_envs is not None

        runtime["cur_step"] += 1
        eval_actions = runner.get_actions(
            runtime["eval_obs"],
            available_actions=runtime["eval_available_actions"],
            add_random=False,
        )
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

        eval_data = (
            eval_obs,
            eval_share_obs,
            eval_rewards,
            eval_dones,
            eval_infos,
            eval_available_actions,
        )
        if hasattr(runner, "eval_logger"):
            if mode == "sync":
                active_mask = [not done for done in runtime["round_done_flags"]]
                runner.eval_logger.eval_per_step(eval_data, active_mask=active_mask)
            elif mode == "once":
                active_mask = [not done for done in runtime["thread_done_flags"]]
                runner.eval_logger.eval_per_step(eval_data, active_mask=active_mask)
            else:
                runner.eval_logger.eval_per_step(eval_data)

        return {
            "eval_data": eval_data,
            "eval_rewards": eval_rewards,
            "eval_dones": eval_dones,
            "eval_infos": eval_infos,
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
            eval_episode = runtime["eval_episode"]
            if mode == "once":
                eval_episode = sum(runtime["thread_done_flags"])
            if mode == "sync":
                eval_episode = sum(runtime["episode_counts"])

            if hasattr(runner, "eval_logger"):
                runner.eval_logger.eval_log(eval_episode)

            eval_episode_rewards = np.concatenate(
                [rewards for rewards in runtime["eval_episode_rewards"] if rewards]
            )
            eval_avg_rew = float(np.mean(eval_episode_rewards))
            eval_avg_len = float(np.mean(runtime["episode_lens"]))

            runner.latest_eval_avg = eval_avg_rew
            runner.eval_episode_lens = runtime["episode_lens"]
            runner.eval_episode_angles = runtime["episode_angles"]
            runner.episode_xs = runtime["episode_xs"]

            self._log_eval_summary(
                mode,
                runtime["step"],
                eval_avg_rew,
                eval_avg_len,
                runtime["eval_battles_won"],
                runtime["eval_score_cnt"],
                eval_episode,
            )
            return eval_avg_rew

        if step_data is None or done_env is None:
            raise RuntimeError("step 阶段需要 step_data 和 done_env")

        eval_rewards = step_data["eval_rewards"]
        eval_infos = step_data["eval_infos"]
        n_threads = runtime["n_threads"]

        for eval_i in range(n_threads):
            if mode == "once" and runtime["thread_done_flags"][eval_i]:
                continue
            if mode == "sync" and runtime["round_done_flags"][eval_i]:
                continue

            runtime["one_episode_rewards"][eval_i].append(eval_rewards[eval_i])
            if "mw" in runner.args["env"]:
                runner.mw_angles[eval_i].append(eval_infos[eval_i][0]["package_angle"])
                runner.mw_max_angles[eval_i] = max(
                    runner.mw_max_angles[eval_i],
                    eval_infos[eval_i][0]["package_angle"],
                )
                if len(runner.mw_angles[eval_i]) > 1:
                    runner.mw_delta_angles.append(
                        abs(runner.mw_angles[eval_i][-1] - runner.mw_angles[eval_i][-2])
                    )
                    runner.mw_max_delta_angles[eval_i] = max(
                        runner.mw_max_delta_angles[eval_i],
                        runner.mw_delta_angles[-1],
                    )
            if "sumo" in runner.args["env"]:
                runner.sumo_system_total_waiting_time.append(
                    eval_infos[eval_i][0]["system_total_waiting_time"]
                )
                runner.sumo_max_system_total_waiting_time[eval_i] = max(
                    runner.sumo_max_system_total_waiting_time[eval_i],
                    eval_infos[eval_i][0]["system_total_waiting_time"],
                )
            if "llm" in runner.args["env"]:
                runner.llm_token_usage.append(eval_infos[eval_i][0]["llm_token_usage"])
                runner.llm_time_usage.append(eval_infos[eval_i][0]["llm_time_usage"])

        if mode == "sync":
            for eval_i in range(n_threads):
                if not runtime["round_done_flags"][eval_i]:
                    runtime["one_episode_len"][eval_i] += 1
        else:
            runtime["one_episode_len"] += 1

        for eval_i in range(n_threads):
            if not done_env[eval_i]:
                continue
            if mode == "once" and runtime["thread_done_flags"][eval_i]:
                continue
            if mode == "sync" and runtime["round_done_flags"][eval_i]:
                continue

            if mode == "once":
                runtime["thread_done_flags"][eval_i] = True
            elif mode == "sync":
                runtime["round_done_flags"][eval_i] = True
            else:
                runtime["eval_episode"] += 1

            if mode != "sync" and hasattr(runner, "eval_logger"):
                runner.eval_logger.eval_thread_done(eval_i)

            if "smac" in runner.args["env"]:
                if "v2" in runner.args["env"]:
                    if eval_infos[eval_i][0]["battle_won"]:
                        runtime["eval_battles_won"] += 1
                elif eval_infos[eval_i][0]["won"]:
                    runtime["eval_battles_won"] += 1
            if "football" in runner.args["env"] and eval_infos[eval_i][0]["score_reward"] > 0:
                runtime["eval_score_cnt"] += 1
            if "mapdn" in runner.args["env"] and eval_infos[eval_i][0]["curr_step"] >= 239:
                runner.mapdn_percentage_of_v_out_of_control.append(
                    eval_infos[eval_i][0]["percentage_of_v_out_of_control"]
                )
                runner.mapdn_percentage_of_lower_than_lower_v.append(
                    eval_infos[eval_i][0]["percentage_of_lower_than_lower_v"]
                )
                runner.mapdn_percentage_of_higher_than_upper_v.append(
                    eval_infos[eval_i][0]["percentage_of_higher_than_upper_v"]
                )
                runner.mapdn_totally_controllable_ratio.append(
                    eval_infos[eval_i][0]["totally_controllable_ratio"]
                )
                runner.mapdn_average_voltage_deviation.append(
                    eval_infos[eval_i][0]["average_voltage_deviation"]
                )
                runner.mapdn_average_voltage.append(eval_infos[eval_i][0]["average_voltage"])
                runner.mapdn_max_voltage_drop_deviation.append(
                    eval_infos[eval_i][0]["max_voltage_drop_deviation"]
                )
                runner.mapdn_max_voltage_rise_deviation.append(
                    eval_infos[eval_i][0]["max_voltage_rise_deviation"]
                )
                runner.mapdn_total_line_loss.append(eval_infos[eval_i][0]["total_line_loss"])
                runner.mapdn_q_loss.append(eval_infos[eval_i][0]["q_loss"])
                runner.mapdn_destroy.append(eval_infos[eval_i][0]["destroy"])
                runner.mapdn_sum_rewards.append(eval_infos[eval_i][0]["sum_rewards"])
            if "mw" in runner.args["env"]:
                runtime["episode_xs"].append(eval_infos[eval_i][0]["package_x"])
                runner.mw_package_x.append(eval_infos[eval_i][0]["package_x"])
                if eval_infos[eval_i][0]["curr_step"] >= 999:
                    runner.mw_angle_data_new.append(runner.mw_max_angles[eval_i])
                    runner.mw_delta_angle_new.append(runner.mw_max_delta_angles[eval_i])
            if "sumo" in runner.args["env"]:
                if runner.sumo_max_system_total_waiting_time[eval_i] >= 2000:
                    runner.sumo_system_total_waiting_time_new.append(
                        runner.sumo_max_system_total_waiting_time[eval_i]
                    )

            runtime["eval_episode_rewards"][eval_i].append(
                np.sum(runtime["one_episode_rewards"][eval_i], axis=0)
            )
            runtime["one_episode_rewards"][eval_i] = []
            runtime["episode_lens"].append(runtime["one_episode_len"][eval_i].copy())
            runtime["one_episode_len"][eval_i] = 0

        should_stop = False
        if mode == "standard":
            should_stop = runtime["eval_episode"] >= runner.algo_args["eval"]["eval_episodes"]
        elif mode == "once":
            runtime["eval_episode"] = sum(runtime["thread_done_flags"])
            should_stop = all(runtime["thread_done_flags"])
        else:
            if all(runtime["round_done_flags"]):
                if hasattr(runner, "eval_logger"):
                    for eval_i in range(n_threads):
                        runner.eval_logger.eval_thread_done(eval_i)
                for eval_i in range(n_threads):
                    runtime["episode_counts"][eval_i] += 1
                runtime["eval_episode"] = sum(runtime["episode_counts"])
                should_stop = all(
                    count >= runtime["eval_episodes_per_thread"]
                    for count in runtime["episode_counts"]
                )
                if not should_stop:
                    runtime["round_done_flags"] = [False] * n_threads

        return {"should_stop": should_stop}

    def _log_eval_summary(
        self,
        mode: EvalMode,
        step: int,
        eval_avg_rew: float,
        eval_avg_len: float,
        eval_battles_won: int,
        eval_score_cnt: int,
        eval_episode: int,
    ) -> None:
        runner = self.harl_runner

        if mode == "standard":
            prefix = "Eval"
            reward_key = "eval_average_episode_rewards"
            len_key = "eval_average_episode_length"
            wandb_reward_key = "eval_average_episode_rewards"
            wandb_len_key = "eval_average_steps"
        elif mode == "once":
            prefix = "Eval once"
            reward_key = "eval_once_average_episode_rewards"
            len_key = "eval_once_average_episode_length"
            wandb_reward_key = "eval_once_average_episode_rewards"
            wandb_len_key = "eval_once_average_steps"
        else:
            prefix = "Eval every thread sync"
            reward_key = "eval_every_thread_sync_average_episode_rewards"
            len_key = "eval_every_thread_sync_average_episode_length"
            wandb_reward_key = "eval_every_thread_sync_average_episode_rewards"
            wandb_len_key = "eval_every_thread_sync_average_steps"

        if "smac" in runner.args["env"]:
            print(
                f"{prefix} win rate is {eval_battles_won / eval_episode}, "
                f"{prefix.lower()} average episode rewards is {eval_avg_rew}, "
                f"{prefix.lower()} average episode length is {eval_avg_len}."
            )
            runner.log_file.write(
                ",".join(
                    map(
                        str,
                        [step, eval_avg_rew, eval_avg_len, eval_battles_won / eval_episode],
                    )
                )
                + "\n"
            )
        elif "football" in runner.args["env"]:
            print(
                f"{prefix} score rate is {eval_score_cnt / eval_episode}, "
                f"{prefix.lower()} average episode rewards is {eval_avg_rew}, "
                f"{prefix.lower()} average episode length is {eval_avg_len}."
            )
            runner.log_file.write(
                ",".join(
                    map(
                        str,
                        [step, eval_avg_rew, eval_avg_len, eval_score_cnt / eval_episode],
                    )
                )
                + "\n"
            )
        else:
            print(
                f"{prefix} average episode reward is {eval_avg_rew}, "
                f"{prefix.lower()} average episode length is {eval_avg_len}.\n"
            )
            runner.log_file.write(",".join(map(str, [step, eval_avg_rew, eval_avg_len])) + "\n")

        runner.log_file.flush()
        runner.writter.add_scalar(reward_key, eval_avg_rew, step)
        runner.writter.add_scalar(len_key, eval_avg_len, step)

        import wandb

        try:
            wandb.log(
                {
                    "step": step,
                    wandb_reward_key: eval_avg_rew,
                    wandb_len_key: eval_avg_len,
                }
            )
        except Exception as exc:
            print(f"Error logging to wandb: {exc}")

    def _render_init_runtime(self, render_mode: str) -> dict[str, Any]:
        return {
            "render_mode": render_mode,
            "render_rgb_array": [],
            "reward_arr": [],
            "episode_rgb_array": [],
            "episode_rewards": 0.0,
            "eval_obs": None,
            "eval_available_actions": None,
        }

    def _render_on_episode_start(self, runtime: dict[str, Any], episode_idx: int) -> None:
        runner = self.harl_runner
        runtime["episode_rgb_array"] = []
        runtime["episode_rewards"] = 0.0

        eval_obs, _, eval_available_actions = runner.envs.reset()
        if runner.manual_expand_dims:
            eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
            eval_available_actions = (
                np.array([eval_available_actions])
                if eval_available_actions is not None
                else None
            )
        runtime["eval_obs"] = eval_obs
        runtime["eval_available_actions"] = eval_available_actions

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

        if runner.manual_expand_dims:
            eval_actions = runner.get_actions(
                eval_obs,
                available_actions=eval_available_actions,
                add_random=False,
            )
            (
                next_obs,
                _,
                eval_rewards,
                eval_dones,
                _,
                next_available_actions,
            ) = runner.envs.step(eval_actions[0])
            runtime["episode_rewards"] += float(np.asarray(eval_rewards[0][0]).reshape(-1)[0])
            next_obs = np.expand_dims(np.array(next_obs), axis=0)
            next_available_actions = (
                np.array([next_available_actions])
                if next_available_actions is not None
                else None
            )
            done = bool(eval_dones[0])
        else:
            eval_actions = runner.get_actions(
                eval_obs,
                available_actions=eval_available_actions,
                add_random=False,
            )
            (
                next_obs,
                _,
                eval_rewards,
                eval_dones,
                _,
                next_available_actions,
            ) = runner.envs.step(eval_actions)
            runtime["episode_rewards"] += float(np.asarray(eval_rewards[0][0][0]).reshape(-1)[0])
            done = bool(eval_dones[0][0])

        runtime["eval_obs"] = next_obs
        runtime["eval_available_actions"] = next_available_actions

        if runner.manual_render:
            if render_mode == "rgb_array":
                runtime["episode_rgb_array"].append(runner.envs.render())
            else:
                runner.envs.render()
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
        print(f"total reward of this episode: {runtime['episode_rewards']}")
        if runner.manual_expand_dims:
            runtime["reward_arr"].append(runtime["episode_rewards"])
        runtime["render_rgb_array"].append(runtime["episode_rgb_array"])

    def _render_collect_outputs(self, runtime: dict[str, Any], render_mode: str) -> Any:
        runner = self.harl_runner
        if "smac" in runner.args["env"]:
            if "v2" in runner.args["env"]:
                runner.envs.env.save_replay()
            else:
                runner.envs.save_replay()
        if render_mode != "rgb_array":
            return None
        return runtime["render_rgb_array"], runtime["reward_arr"], {}

    def _render_parallel(self, render_mode: str) -> Any:
        runner = self.harl_runner
        total_episodes = runner.algo_args["render"]["render_episodes"]
        n_batches = (total_episodes + runner.env_num - 1) // runner.env_num

        print(
            f"Parallel render: {total_episodes} episodes, "
            f"{runner.env_num} envs, {n_batches} batches"
        )

        all_rgb_arrays: list[Any] = []
        all_rewards: list[float] = []
        episode_counter = 0

        for _batch_idx in range(n_batches):
            remaining = total_episodes - episode_counter
            batch_size = min(runner.env_num, remaining)

            batch_frames, batch_rewards = self._render_parallel_batch(render_mode)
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
        return all_rgb_arrays, all_rewards, {}

    def _render_parallel_batch(self, render_mode: str) -> tuple[list[list[Any]], list[float]]:
        runner = self.harl_runner
        eval_obs, _, eval_available_actions = runner.envs.reset()

        episode_frames: list[list[Any]] = [[] for _ in range(runner.env_num)]
        episode_rewards = [0.0 for _ in range(runner.env_num)]
        done_flags = [False] * runner.env_num
        step_counts = [0] * runner.env_num

        while not all(done_flags):
            eval_actions = runner.get_actions(
                eval_obs,
                available_actions=eval_available_actions,
                add_random=False,
            )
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
                    print(
                        f"Episode done: reward={episode_rewards[env_idx]:.2f}, "
                        f"steps={step_counts[env_idx]}"
                    )

        return episode_frames, episode_rewards

    def execute(self, mode: RunnerMode, *args: Any, **kwargs: Any) -> Any:
        runner = self.bootstrap()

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
