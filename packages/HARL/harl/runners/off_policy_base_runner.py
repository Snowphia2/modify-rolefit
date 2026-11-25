"""Base runner for off-policy algorithms."""

import os
import time
import torch
import numpy as np
import setproctitle
from harl.common.valuenorm import ValueNorm
from torch.distributions import Categorical
from harl.utils.trans_tools import _t2n
from harl.utils.envs_tools import (
    make_eval_env,
    make_train_env,
    make_render_env,
    set_seed,
    get_num_agents,
)
from harl.utils.models_tools import init_device
from harl.utils.configs_tools import init_dir, save_config, get_task_name
from harl.algorithms.actors import ALGO_REGISTRY
from harl.algorithms.critics import CRITIC_REGISTRY
from harl.common.buffers.off_policy_buffer_ep import OffPolicyBufferEP
from harl.common.buffers.off_policy_buffer_fp import OffPolicyBufferFP
from harl.envs import LOGGER_REGISTRY


class OffPolicyBaseRunner:
    """Base runner for off-policy algorithms."""

    def __init__(self, args, algo_args, env_args):
        """Initialize the OffPolicyBaseRunner class.
        Args:
            args: command-line arguments parsed by argparse. Three keys: algo, env, exp_name.
            algo_args: arguments related to algo, loaded from config file and updated with unparsed command-line arguments.
            env_args: arguments related to env, loaded from config file and updated with unparsed command-line arguments.
        """
        # ✨ 初始化 logger（如果尚未初始化）
        try:
            from common_logger import setup_logger, get_logger

            # 从 env_args 获取 log_level，默认 INFO
            log_level = env_args.get("log_level", "INFO")
            setup_logger(log_level)
            self.logger = get_logger(__name__)
        except ImportError:
            # 如果 common_logger 未安装，使用标准 logging
            import logging

            logging.basicConfig(level=logging.INFO)
            self.logger = logging.getLogger(__name__)

        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args
        self.best_eval = None
        self.latest_eval_avg = -1000
        self.eval_episode_lens = []
        self.eval_episode_angles = []
        self.episode_xs = []

        if "policy_freq" in self.algo_args["algo"]:
            self.policy_freq = self.algo_args["algo"]["policy_freq"]
        else:
            self.policy_freq = 1

        self.state_type = env_args.get("state_type", "EP")
        self.share_param = algo_args["algo"]["share_param"]
        self.fixed_order = algo_args["algo"]["fixed_order"]

        set_seed(algo_args["seed"])
        self.device = init_device(algo_args["device"])
        self.task_name = get_task_name(args["env"], env_args)
        if not self.algo_args["render"]["use_render"]:
            # ✨ 传递 logger_args（如果存在）
            logger_args = None
            if "logger" in algo_args:
                logger_args = {
                    "run_group": algo_args["logger"].get("run_group"),
                    "experiment_dir": algo_args["logger"].get("experiment_dir"),
                    "job_type": algo_args["logger"].get("job_type", "train"),
                }
                # 只传递非 None 的字段
                logger_args = {k: v for k, v in logger_args.items() if v is not None}

            self.run_dir, self.log_dir, self.save_dir, self.writter = init_dir(
                args["env"],
                env_args,
                args["algo"],
                args["exp_name"],
                algo_args["seed"]["seed"],
                logger_path=algo_args["logger"]["log_dir"],
                logger_args=logger_args if logger_args else None,  # ✨ 新增参数
            )

            # ✨ 保存 run_group 供 wandb 使用
            if logger_args and "run_group" in logger_args:
                self.run_group = logger_args["run_group"]
            else:
                self.run_group = None

            save_config(args, algo_args, env_args, self.run_dir)
            self.log_file = open(
                os.path.join(self.run_dir, "progress.txt"), "w", encoding="utf-8"
            )
        setproctitle.setproctitle(
            str(args["algo"]) + "-" + str(args["env"]) + "-" + str(args["exp_name"])
        )

        # env
        if self.algo_args["render"]["use_render"]:  # make envs for rendering
            # 获取并行 render 线程数（默认 1，保持向后兼容）
            n_render_threads = self.algo_args["render"].get("n_render_threads", 1)
            render_episodes = self.algo_args["render"]["render_episodes"]

            # 如果 episodes < threads，自动降低线程数避免浪费
            if n_render_threads > render_episodes:
                self.logger.info(
                    "n_render_threads (%d) > render_episodes (%d), 自动调整为 %d",
                    n_render_threads,
                    render_episodes,
                    render_episodes,
                )
                n_render_threads = render_episodes

            (
                self.envs,
                self.manual_render,
                self.manual_expand_dims,
                self.manual_delay,
                self.env_num,
            ) = make_render_env(
                args["env"], algo_args["seed"]["seed"], env_args, n_render_threads
            )
        else:  # make envs for training and evaluation
            self.envs = make_train_env(
                args["env"],
                algo_args["seed"]["seed"],
                algo_args["train"]["n_rollout_threads"],
                env_args,
            )
            self.eval_envs = (
                make_eval_env(
                    args["env"],
                    algo_args["seed"]["seed"],
                    algo_args["eval"]["n_eval_rollout_threads"],
                    env_args,
                )
                if algo_args["eval"]["use_eval"]
                else None
            )
        self.num_agents = get_num_agents(args["env"], env_args, self.envs)
        assert self.num_agents is not None, "num_agents is None"

        # 创建 eval_logger（仅用于 eval 阶段，仅在非 render 模式下）
        if not self.algo_args["render"]["use_render"]:
            self.eval_logger = LOGGER_REGISTRY[args["env"]](
                args, algo_args, env_args, self.num_agents, self.writter, self.run_dir
            )

        self.agent_deaths = np.zeros(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1)
        )

        self.action_spaces = self.envs.action_space
        for agent_id in range(self.num_agents):
            self.action_spaces[agent_id].seed(algo_args["seed"]["seed"] + agent_id + 1)

        # print("share_observation_space: ", self.envs.share_observation_space)
        # print("observation_space: ", self.envs.observation_space)
        # print("action_space: ", self.envs.action_space)

        if self.share_param:
            self.actor = []
            agent = ALGO_REGISTRY[args["algo"]](
                {**algo_args["model"], **algo_args["algo"]},
                self.envs.observation_space[0],
                self.envs.action_space[0],
                device=self.device,
            )
            self.actor.append(agent)
            for agent_id in range(1, self.num_agents):
                assert (
                    self.envs.observation_space[agent_id]
                    == self.envs.observation_space[0]
                ), (
                    "Agents have heterogeneous observation spaces, parameter sharing is not valid."
                )
                assert self.envs.action_space[agent_id] == self.envs.action_space[0], (
                    "Agents have heterogeneous action spaces, parameter sharing is not valid."
                )
                self.actor.append(self.actor[0])
        else:
            self.actor = []
            for agent_id in range(self.num_agents):
                agent = ALGO_REGISTRY[args["algo"]](
                    {**algo_args["model"], **algo_args["algo"]},
                    self.envs.observation_space[agent_id],
                    self.envs.action_space[agent_id],
                    device=self.device,
                )
                self.actor.append(agent)

        if not self.algo_args["render"]["use_render"]:
            self.critic = CRITIC_REGISTRY[args["algo"]](
                {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                self.envs.share_observation_space[0],
                self.envs.action_space,
                self.num_agents,
                self.state_type,
                device=self.device,
            )
            if self.state_type == "EP":
                self.buffer = OffPolicyBufferEP(
                    {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                    self.envs.share_observation_space[0],
                    self.num_agents,
                    self.envs.observation_space,
                    self.envs.action_space,
                )
            elif self.state_type == "FP":
                self.buffer = OffPolicyBufferFP(
                    {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                    self.envs.share_observation_space[0],
                    self.num_agents,
                    self.envs.observation_space,
                    self.envs.action_space,
                )
            else:
                raise NotImplementedError

        if (
            "use_valuenorm" in self.algo_args["train"].keys()
            and self.algo_args["train"]["use_valuenorm"]
        ):
            self.value_normalizer = ValueNorm(1, device=self.device)
        else:
            self.value_normalizer = None

        if self.algo_args["train"]["model_dir"] is not None:
            self.restore()

        self.total_it = 0  # total iteration

        if (
            "auto_alpha" in self.algo_args["algo"].keys()
            and self.algo_args["algo"]["auto_alpha"]
        ):
            self.target_entropy = []
            for agent_id in range(self.num_agents):
                if (
                    self.envs.action_space[agent_id].__class__.__name__ == "Box"
                ):  # Differential entropy can be negative
                    self.target_entropy.append(
                        -np.prod(self.envs.action_space[agent_id].shape)
                    )
                else:  # Discrete entropy is always positive. Thus we set the max possible entropy as the target entropy
                    self.target_entropy.append(
                        -0.98
                        * np.log(1.0 / np.prod(self.envs.action_space[agent_id].shape))
                    )
            self.log_alpha = []
            self.alpha_optimizer = []
            self.alpha = []
            for agent_id in range(self.num_agents):
                _log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
                self.log_alpha.append(_log_alpha)
                self.alpha_optimizer.append(
                    torch.optim.Adam(
                        [_log_alpha], lr=self.algo_args["algo"]["alpha_lr"]
                    )
                )
                self.alpha.append(torch.exp(_log_alpha.detach()))
        elif "alpha" in self.algo_args["algo"].keys():
            self.alpha = [self.algo_args["algo"]["alpha"]] * self.num_agents

    def run(self):
        """Run the training (or rendering) pipeline."""
        assert self.num_agents is not None, "num_agents is None"
        assert self.envs is not None, "envs is None"

        if self.algo_args["render"]["use_render"]:  # render, not train
            self.render()
            return
        self.train_episode_rewards = np.zeros(
            self.algo_args["train"]["n_rollout_threads"]
        )
        self.done_episodes_rewards = []
        # warmup
        print("start warmup")
        obs, share_obs, available_actions = self.warmup()
        print("finish warmup, start training")
        # train and eval
        steps = (
            self.algo_args["train"]["num_env_steps"]
            // self.algo_args["train"]["n_rollout_threads"]
        )
        update_num = int(  # update number per train
            self.algo_args["train"]["update_per_train"]
            * self.algo_args["train"]["train_interval"]
        )
        for step in range(1, steps + 1):
            actions = self.get_actions(
                obs, available_actions=available_actions, add_random=True
            )
            (
                new_obs,
                new_share_obs,
                rewards,
                dones,
                infos,
                new_available_actions,
            ) = self.envs.step(
                actions
            )  # rewards: (n_threads, n_agents, 1); dones: (n_threads, n_agents)
            # available_actions: (n_threads, ) of None or (n_threads, n_agents, action_number)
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
            self.insert(data)
            obs = new_obs
            share_obs = new_share_obs
            available_actions = new_available_actions
            if step % self.algo_args["train"]["train_interval"] == 0:
                if self.algo_args["train"]["use_linear_lr_decay"]:
                    if self.share_param:
                        self.actor[0].lr_decay(step, steps)
                    else:
                        for agent_id in range(self.num_agents):
                            self.actor[agent_id].lr_decay(step, steps)
                    self.critic.lr_decay(step, steps)
                for _ in range(update_num):
                    self.train()
            if step % self.algo_args["train"]["eval_interval"] == 0:
                cur_step = (
                    self.algo_args["train"]["warmup_steps"]
                    + step * self.algo_args["train"]["n_rollout_threads"]
                )
                if self.algo_args["eval"]["use_eval"]:
                    print(
                        f"Env {self.args['env']} Task {self.task_name} Algo {self.args['algo']} Exp {self.args['exp_name']} Evaluation at step {cur_step} / {self.algo_args['train']['num_env_steps']}:"
                    )
                    self.eval(cur_step)
                    if self.best_eval is None:
                        # Reward scales vary substantially across environments. The first
                        # evaluation is always a valid candidate.
                        self.best_eval = float("-inf")
                    eval_result = self.latest_eval_avg
                    if eval_result > self.best_eval:
                        print(f"New best eval {eval_result}")
                        self.save()
                        self.best_eval = eval_result
                else:
                    print(
                        f"Env {self.args['env']} Task {self.task_name} Algo {self.args['algo']} Exp {self.args['exp_name']} Step {cur_step} / {self.algo_args['train']['num_env_steps']}, average step reward in buffer: {self.buffer.get_mean_rewards()}.\n"
                    )
                    if len(self.done_episodes_rewards) > 0:
                        aver_episode_rewards = np.mean(self.done_episodes_rewards)
                        print(
                            "Some episodes done, average episode reward is {}.\n".format(
                                aver_episode_rewards
                            )
                        )
                        self.log_file.write(
                            ",".join(map(str, [cur_step, aver_episode_rewards])) + "\n"
                        )
                        self.log_file.flush()
                        self.done_episodes_rewards = []
                    self.save()

        # Always retain the final policy, including runs whose evaluation return
        # never exceeds the previous best. This checkpoint can be evaluated or
        # used to resume training.
        final_save_dir = os.path.join(self.save_dir, "final")
        os.makedirs(final_save_dir, exist_ok=True)
        self.save(final_save_dir)

    def warmup(self):
        """Warmup the replay buffer with random actions"""
        warmup_steps = (
            self.algo_args["train"]["warmup_steps"]
            // self.algo_args["train"]["n_rollout_threads"]
        )
        # obs: (n_threads, n_agents, dim)
        # share_obs: (n_threads, n_agents, dim)
        # available_actions: (threads, n_agents, dim)
        obs, share_obs, available_actions = self.envs.reset()
        for _ in range(warmup_steps):
            # action: (n_threads, n_agents, dim)
            actions = self.sample_actions(available_actions)
            (
                new_obs,
                new_share_obs,
                rewards,
                dones,
                infos,
                new_available_actions,
            ) = self.envs.step(actions)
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
            self.insert(data)
            obs = new_obs
            share_obs = new_share_obs
            available_actions = new_available_actions
        return obs, share_obs, available_actions

    def insert(self, data):
        (
            share_obs,  # (n_threads, n_agents, share_obs_dim)
            obs,  # (n_agents, n_threads, obs_dim)
            actions,  # (n_agents, n_threads, action_dim)
            available_actions,  # None or (n_agents, n_threads, action_number)
            rewards,  # (n_threads, n_agents, 1)
            dones,  # (n_threads, n_agents)
            infos,  # type: list, shape: (n_threads, n_agents)
            next_share_obs,  # (n_threads, n_agents, next_share_obs_dim)
            next_obs,  # (n_threads, n_agents, next_obs_dim)
            next_available_actions,  # None or (n_agents, n_threads, next_action_number)
        ) = data

        dones_env = np.all(dones, axis=1)  # if all agents are done, then env is done
        reward_env = np.mean(rewards, axis=1).flatten()
        self.train_episode_rewards += reward_env

        # valid_transition denotes whether each transition is valid or not (invalid if corresponding agent is dead)
        # shape: (n_threads, n_agents, 1)
        valid_transitions = 1 - self.agent_deaths

        self.agent_deaths = np.expand_dims(dones, axis=-1)

        # terms use False to denote truncation and True to denote termination
        if self.state_type == "EP":
            terms = np.full((self.algo_args["train"]["n_rollout_threads"], 1), False)
            for i in range(self.algo_args["train"]["n_rollout_threads"]):
                if dones_env[i]:
                    if not (
                        "bad_transition" in infos[i][0].keys()
                        and infos[i][0]["bad_transition"] == True  # noqa: E712
                    ):
                        terms[i][0] = True
        elif self.state_type == "FP":
            terms = np.full(
                (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
                False,
            )
            for i in range(self.algo_args["train"]["n_rollout_threads"]):
                for agent_id in range(self.num_agents):
                    if dones[i][agent_id]:
                        if not (
                            "bad_transition" in infos[i][agent_id].keys()
                            and infos[i][agent_id]["bad_transition"] == True  # noqa: E712
                        ):
                            terms[i][agent_id][0] = True

        for i in range(self.algo_args["train"]["n_rollout_threads"]):
            if dones_env[i]:
                self.done_episodes_rewards.append(self.train_episode_rewards[i])
                self.train_episode_rewards[i] = 0
                self.agent_deaths = np.zeros(
                    (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1)
                )
                if "original_obs" in infos[i][0]:
                    next_obs[i] = infos[i][0]["original_obs"].copy()
                if "original_state" in infos[i][0]:
                    next_share_obs[i] = infos[i][0]["original_state"].copy()

        if self.state_type == "EP":
            data = (
                share_obs[:, 0],  # (n_threads, share_obs_dim)
                obs,  # (n_agents, n_threads, obs_dim)
                actions,  # (n_agents, n_threads, action_dim)
                available_actions,  # None or (n_agents, n_threads, action_number)
                rewards[:, 0],  # (n_threads, 1)
                np.expand_dims(dones_env, axis=-1),  # (n_threads, 1)
                valid_transitions.transpose(1, 0, 2),  # (n_agents, n_threads, 1)
                terms,  # (n_threads, 1)
                next_share_obs[:, 0],  # (n_threads, next_share_obs_dim)
                next_obs.transpose(1, 0, 2),  # (n_agents, n_threads, next_obs_dim)
                next_available_actions,  # None or (n_agents, n_threads, next_action_number)
            )
        elif self.state_type == "FP":
            data = (
                share_obs,  # (n_threads, n_agents, share_obs_dim)
                obs,  # (n_agents, n_threads, obs_dim)
                actions,  # (n_agents, n_threads, action_dim)
                available_actions,  # None or (n_agents, n_threads, action_number)
                rewards,  # (n_threads, n_agents, 1)
                np.expand_dims(dones, axis=-1),  # (n_threads, n_agents, 1)
                valid_transitions.transpose(1, 0, 2),  # (n_agents, n_threads, 1)
                terms,  # (n_threads, n_agents, 1)
                next_share_obs,  # (n_threads, n_agents, next_share_obs_dim)
                next_obs.transpose(1, 0, 2),  # (n_agents, n_threads, next_obs_dim)
                next_available_actions,  # None or (n_agents, n_threads, next_action_number)
            )

        self.buffer.insert(data)

    def sample_actions(self, available_actions=None):
        """Sample random actions for warmup.
        Args:
            available_actions: (np.ndarray) denotes which actions are available to agent (if None, all actions available),
                                 shape is (n_threads, n_agents, action_number) or (n_threads, ) of None
        Returns:
            actions: (np.ndarray) sampled actions, shape is (n_threads, n_agents, dim)
        """
        actions = []
        for agent_id in range(self.num_agents):
            action = []
            for thread in range(self.algo_args["train"]["n_rollout_threads"]):
                if available_actions[thread] is None:
                    action.append(self.action_spaces[agent_id].sample())
                else:
                    action.append(
                        Categorical(
                            torch.tensor(available_actions[thread, agent_id, :])
                        ).sample()
                    )
            actions.append(action)
        if self.envs.action_space[agent_id].__class__.__name__ == "Discrete":
            return np.expand_dims(np.array(actions).transpose(1, 0), axis=-1)

        return np.array(actions).transpose(1, 0, 2)

    @torch.no_grad()
    def get_actions(self, obs, available_actions=None, add_random=True):
        """Get actions for rollout.
        Args:
            obs: (np.ndarray) input observation, shape is (n_threads, n_agents, dim)
            available_actions: (np.ndarray) denotes which actions are available to agent (if None, all actions available),
                                 shape is (n_threads, n_agents, action_number) or (n_threads, ) of None
            add_random: (bool) whether to add randomness
        Returns:
            actions: (np.ndarray) agent actions, shape is (n_threads, n_agents, dim)
        """
        if self.args["algo"] == "hasac":
            actions = []
            for agent_id in range(self.num_agents):
                if (
                    len(np.array(available_actions).shape) == 3
                ):  # (n_threads, n_agents, action_number)
                    actions.append(
                        _t2n(
                            self.actor[agent_id].get_actions(
                                obs[:, agent_id],
                                available_actions[:, agent_id],
                                add_random,
                            )
                        )
                    )
                else:  # (n_threads, ) of None
                    actions.append(
                        _t2n(
                            self.actor[agent_id].get_actions(
                                obs[:, agent_id], stochastic=add_random
                            )
                        )
                    )
        else:
            actions = []
            for agent_id in range(self.num_agents):
                actions.append(
                    _t2n(self.actor[agent_id].get_actions(obs[:, agent_id], add_random))
                )
        return np.array(actions).transpose(1, 0, 2)

    def train(self):
        """Train the model"""
        raise NotImplementedError

    @torch.no_grad()
    def eval(self, step=0):
        """Evaluate the model"""
        eval_episode_rewards = []
        one_episode_rewards = []
        for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
            one_episode_rewards.append([])
            eval_episode_rewards.append([])
        eval_episode = 0
        eval_battles_won = 0
        eval_score_cnt = 0
        episode_lens = []
        episode_xs = []
        episode_angles = [
            [] for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]
        one_episode_len = np.zeros(
            self.algo_args["eval"]["n_eval_rollout_threads"], dtype=np.int32
        )

        # define loggers here one env by one env

        # sumo
        self.sumo_system_total_waiting_time = []
        self.sumo_system_total_waiting_time_new = []
        self.sumo_max_system_total_waiting_time = [
            -1e9 + 7 for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]

        # mapdn
        self.mapdn_percentage_of_v_out_of_control = []
        self.mapdn_percentage_of_lower_than_lower_v = []
        self.mapdn_percentage_of_higher_than_upper_v = []
        self.mapdn_totally_controllable_ratio = []
        self.mapdn_average_voltage_deviation = []
        self.mapdn_average_voltage = []
        self.mapdn_max_voltage_drop_deviation = []
        self.mapdn_max_voltage_rise_deviation = []
        self.mapdn_total_line_loss = []
        self.mapdn_q_loss = []
        self.mapdn_destroy = []
        self.mapdn_sum_rewards = []

        # mw
        self.mw_angles = [
            [] for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]
        self.mw_package_x = []
        self.mw_delta_angles = []
        self.mw_max_angles = [
            -1e9 + 7 for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]
        self.mw_max_delta_angles = [
            -1e9 + 7 for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]
        self.mw_angle_data_new = []
        self.mw_delta_angle_new = []

        # for all llms
        self.llm_token_usage = []
        self.llm_time_usage = []

        cur_step = 0

        assert self.eval_envs is not None
        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        # 初始化 eval_logger（hack：设置 episode 为 0，因为 Off-Policy 训练阶段没有 episode 概念）
        if hasattr(self, "eval_logger"):
            self.eval_logger.episode = 0
            self.eval_logger.eval_init()

        while True:
            cur_step += 1
            eval_actions = self.get_actions(
                eval_obs, available_actions=eval_available_actions, add_random=False
            )
            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)

            # 调用 eval_logger 的 per_step 回调
            if hasattr(self, "eval_logger"):
                eval_data = (
                    eval_obs,
                    eval_share_obs,
                    eval_rewards,
                    eval_dones,
                    eval_infos,
                    eval_available_actions,
                )
                self.eval_logger.eval_per_step(eval_data)

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                one_episode_rewards[eval_i].append(eval_rewards[eval_i])
                # if cur_step <= eval_infos[eval_i][0]["curr_step"] + 1:
                #     episode_angles[eval_i].append(
                #         eval_infos[eval_i][0]["package_angle"]
                #     )
                if "mw" in self.args["env"]:
                    self.mw_angles[eval_i].append(
                        eval_infos[eval_i][0]["package_angle"]
                    )
                    self.mw_max_angles[eval_i] = max(
                        self.mw_max_angles[eval_i],
                        eval_infos[eval_i][0]["package_angle"],
                    )
                    if len(self.mw_angles[eval_i]) > 1:
                        self.mw_delta_angles.append(
                            abs(self.mw_angles[eval_i][-1] - self.mw_angles[eval_i][-2])
                        )
                        self.mw_max_delta_angles[eval_i] = max(
                            self.mw_max_delta_angles[eval_i],
                            self.mw_delta_angles[-1],
                        )

                if "sumo" in self.args["env"]:
                    self.sumo_system_total_waiting_time.append(
                        eval_infos[eval_i][0]["system_total_waiting_time"]
                    )
                    self.sumo_max_system_total_waiting_time[eval_i] = max(
                        self.sumo_max_system_total_waiting_time[eval_i],
                        eval_infos[eval_i][0]["system_total_waiting_time"],
                    )
                if "llm" in self.args["env"]:
                    self.llm_token_usage.append(
                        eval_infos[eval_i][0]["llm_token_usage"]
                    )
                    self.llm_time_usage.append(eval_infos[eval_i][0]["llm_time_usage"])
            one_episode_len += 1

            eval_dones_env = np.all(eval_dones, axis=1)

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                if eval_dones_env[eval_i]:
                    eval_episode += 1
                    # 调用 eval_logger 的 thread_done 回调
                    if hasattr(self, "eval_logger"):
                        self.eval_logger.eval_thread_done(eval_i)
                    if "smac" in self.args["env"]:
                        assert eval_battles_won is not None
                        if "v2" in self.args["env"]:
                            if eval_infos[eval_i][0]["battle_won"]:
                                eval_battles_won += 1
                        else:
                            if eval_infos[eval_i][0]["won"]:
                                eval_battles_won += 1
                    if "football" in self.args["env"]:
                        assert eval_score_cnt is not None
                        if eval_infos[eval_i][0]["score_reward"] > 0:
                            eval_score_cnt += 1
                    if (
                        "mapdn" in self.args["env"]
                        and eval_infos[eval_i][0]["curr_step"] >= 239
                    ):
                        self.mapdn_percentage_of_v_out_of_control.append(
                            eval_infos[eval_i][0]["percentage_of_v_out_of_control"]
                        )
                        self.mapdn_percentage_of_lower_than_lower_v.append(
                            eval_infos[eval_i][0]["percentage_of_lower_than_lower_v"]
                        )
                        self.mapdn_percentage_of_higher_than_upper_v.append(
                            eval_infos[eval_i][0]["percentage_of_higher_than_upper_v"]
                        )
                        self.mapdn_totally_controllable_ratio.append(
                            eval_infos[eval_i][0]["totally_controllable_ratio"]
                        )
                        self.mapdn_average_voltage_deviation.append(
                            eval_infos[eval_i][0]["average_voltage_deviation"]
                        )
                        self.mapdn_average_voltage.append(
                            eval_infos[eval_i][0]["average_voltage"]
                        )
                        self.mapdn_max_voltage_drop_deviation.append(
                            eval_infos[eval_i][0]["max_voltage_drop_deviation"]
                        )
                        self.mapdn_max_voltage_rise_deviation.append(
                            eval_infos[eval_i][0]["max_voltage_rise_deviation"]
                        )
                        self.mapdn_total_line_loss.append(
                            eval_infos[eval_i][0]["total_line_loss"]
                        )
                        self.mapdn_q_loss.append(eval_infos[eval_i][0]["q_loss"])
                        self.mapdn_destroy.append(eval_infos[eval_i][0]["destroy"])
                        self.mapdn_sum_rewards.append(
                            eval_infos[eval_i][0]["sum_rewards"]
                        )

                    if "mw" in self.args["env"]:
                        episode_xs.append(eval_infos[eval_i][0]["package_x"])
                        self.mw_package_x.append(eval_infos[eval_i][0]["package_x"])
                        if eval_infos[eval_i][0]["curr_step"] >= 999:
                            self.mw_angle_data_new.append(self.mw_max_angles[eval_i])
                            self.mw_delta_angle_new.append(
                                self.mw_max_delta_angles[eval_i]
                            )
                    if "sumo" in self.args["env"]:
                        if self.sumo_max_system_total_waiting_time[eval_i] >= 2000:
                            self.sumo_system_total_waiting_time_new.append(
                                self.sumo_max_system_total_waiting_time[eval_i]
                            )
                    eval_episode_rewards[eval_i].append(
                        np.sum(one_episode_rewards[eval_i], axis=0)
                    )
                    one_episode_rewards[eval_i] = []
                    episode_lens.append(one_episode_len[eval_i].copy())
                    one_episode_len[eval_i] = 0

            if eval_episode >= self.algo_args["eval"]["eval_episodes"]:
                # 调用 eval_logger 的 eval_log 回调
                if hasattr(self, "eval_logger"):
                    self.eval_logger.eval_log(eval_episode)

                # eval_log returns whether the current model should be saved
                eval_episode_rewards = np.concatenate(
                    [rewards for rewards in eval_episode_rewards if rewards]
                )
                eval_avg_rew = np.mean(eval_episode_rewards)
                self.latest_eval_avg = eval_avg_rew
                eval_avg_len = np.mean(episode_lens)

                self.eval_episode_lens = episode_lens
                self.eval_episode_angles = episode_angles
                self.episode_xs = episode_xs
                if "smac" in self.args["env"]:
                    print(
                        "Eval win rate is {}, eval average episode rewards is {}, eval average episode length is {}.".format(
                            eval_battles_won / eval_episode, eval_avg_rew, eval_avg_len
                        )
                    )
                elif "football" in self.args["env"]:
                    print(
                        "Eval score rate is {}, eval average episode rewards is {}, eval average episode length is {}.".format(
                            eval_score_cnt / eval_episode, eval_avg_rew, eval_avg_len
                        )
                    )
                else:
                    print(
                        f"Eval average episode reward is {eval_avg_rew}, eval average episode length is {eval_avg_len}.\n"
                    )
                if "smac" in self.args["env"]:
                    self.log_file.write(
                        ",".join(
                            map(
                                str,
                                [
                                    step,
                                    eval_avg_rew,
                                    eval_avg_len,
                                    eval_battles_won / eval_episode,
                                ],
                            )
                        )
                        + "\n"
                    )
                elif "football" in self.args["env"]:
                    self.log_file.write(
                        ",".join(
                            map(
                                str,
                                [
                                    step,
                                    eval_avg_rew,
                                    eval_avg_len,
                                    eval_score_cnt / eval_episode,
                                ],
                            )
                        )
                        + "\n"
                    )
                else:
                    self.log_file.write(
                        ",".join(map(str, [step, eval_avg_rew, eval_avg_len])) + "\n"
                    )
                self.log_file.flush()
                self.writter.add_scalar(
                    "eval_average_episode_rewards", eval_avg_rew, step
                )
                self.writter.add_scalar(
                    "eval_average_episode_length", eval_avg_len, step
                )

                import wandb

                try:
                    wandb.log(
                        {
                            "step": step,
                            "eval_average_episode_rewards": eval_avg_rew,
                            "eval_average_steps": eval_avg_len,
                        }
                    )
                except Exception as e:
                    print(f"Error logging to wandb: {e}")
                break

    @torch.no_grad()
    def eval_once(self, step=0):
        """
        Eval Once 模式：每个 thread 只执行一个 episode

        与 eval() 的区别：
        - eval(): 累计所有 thread 的 episode 数达到 eval_episodes 才停止
        - eval_once(): 每个 thread 完成第一个 episode 后就停止
        """
        eval_episode_rewards = []
        one_episode_rewards = []
        for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
            one_episode_rewards.append([])
            eval_episode_rewards.append([])
        eval_episode = 0
        eval_battles_won = 0
        eval_score_cnt = 0
        episode_lens = []
        episode_xs = []
        episode_angles = [
            [] for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]
        one_episode_len = np.zeros(
            self.algo_args["eval"]["n_eval_rollout_threads"], dtype=np.int32
        )

        # 跟踪每个 thread 是否已完成第一个 episode
        thread_done_flags = [False] * self.algo_args["eval"]["n_eval_rollout_threads"]

        # define loggers here one env by one env

        # sumo
        self.sumo_system_total_waiting_time = []
        self.sumo_system_total_waiting_time_new = []
        self.sumo_max_system_total_waiting_time = [
            -1e9 + 7 for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]

        # mapdn
        self.mapdn_percentage_of_v_out_of_control = []
        self.mapdn_percentage_of_lower_than_lower_v = []
        self.mapdn_percentage_of_higher_than_upper_v = []
        self.mapdn_totally_controllable_ratio = []
        self.mapdn_average_voltage_deviation = []
        self.mapdn_average_voltage = []
        self.mapdn_max_voltage_drop_deviation = []
        self.mapdn_max_voltage_rise_deviation = []
        self.mapdn_total_line_loss = []
        self.mapdn_q_loss = []
        self.mapdn_destroy = []
        self.mapdn_sum_rewards = []

        # mw
        self.mw_angles = [
            [] for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]
        self.mw_package_x = []
        self.mw_delta_angles = []
        self.mw_max_angles = [
            -1e9 + 7 for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]
        self.mw_max_delta_angles = [
            -1e9 + 7 for _ in range(self.algo_args["eval"]["n_eval_rollout_threads"])
        ]
        self.mw_angle_data_new = []
        self.mw_delta_angle_new = []

        # for all llms
        self.llm_token_usage = []
        self.llm_time_usage = []

        cur_step = 0

        assert self.eval_envs is not None
        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        # 初始化 eval_logger（hack：设置 episode 为 0，因为 Off-Policy 训练阶段没有 episode 概念）
        if hasattr(self, "eval_logger"):
            self.eval_logger.episode = 0
            self.eval_logger.eval_init()

        while not all(thread_done_flags):
            cur_step += 1
            eval_actions = self.get_actions(
                eval_obs, available_actions=eval_available_actions, add_random=False
            )
            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)

            # 调用 eval_logger 的 per_step 回调
            if hasattr(self, "eval_logger"):
                eval_data = (
                    eval_obs,
                    eval_share_obs,
                    eval_rewards,
                    eval_dones,
                    eval_infos,
                    eval_available_actions,
                )
                # 构造 active_mask：只对未完成的 thread 收集数据
                active_mask = [not done for done in thread_done_flags]
                self.eval_logger.eval_per_step(eval_data, active_mask=active_mask)

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                # 只记录未完成的 thread 的数据
                if not thread_done_flags[eval_i]:
                    one_episode_rewards[eval_i].append(eval_rewards[eval_i])
                    if "mw" in self.args["env"]:
                        self.mw_angles[eval_i].append(
                            eval_infos[eval_i][0]["package_angle"]
                        )
                        self.mw_max_angles[eval_i] = max(
                            self.mw_max_angles[eval_i],
                            eval_infos[eval_i][0]["package_angle"],
                        )
                        if len(self.mw_angles[eval_i]) > 1:
                            self.mw_delta_angles.append(
                                abs(
                                    self.mw_angles[eval_i][-1]
                                    - self.mw_angles[eval_i][-2]
                                )
                            )
                            self.mw_max_delta_angles[eval_i] = max(
                                self.mw_max_delta_angles[eval_i],
                                self.mw_delta_angles[-1],
                            )

                    if "sumo" in self.args["env"]:
                        self.sumo_system_total_waiting_time.append(
                            eval_infos[eval_i][0]["system_total_waiting_time"]
                        )
                        self.sumo_max_system_total_waiting_time[eval_i] = max(
                            self.sumo_max_system_total_waiting_time[eval_i],
                            eval_infos[eval_i][0]["system_total_waiting_time"],
                        )
                    if "llm" in self.args["env"]:
                        self.llm_token_usage.append(
                            eval_infos[eval_i][0]["llm_token_usage"]
                        )
                        self.llm_time_usage.append(
                            eval_infos[eval_i][0]["llm_time_usage"]
                        )
            one_episode_len += 1

            eval_dones_env = np.all(eval_dones, axis=1)

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                if eval_dones_env[eval_i] and not thread_done_flags[eval_i]:
                    # 第一次完成，标记为 done
                    thread_done_flags[eval_i] = True
                    eval_episode += 1
                    # 调用 eval_logger 的 thread_done 回调
                    if hasattr(self, "eval_logger"):
                        self.eval_logger.eval_thread_done(eval_i)
                    if "smac" in self.args["env"]:
                        assert eval_battles_won is not None
                        if "v2" in self.args["env"]:
                            if eval_infos[eval_i][0]["battle_won"]:
                                eval_battles_won += 1
                        else:
                            if eval_infos[eval_i][0]["won"]:
                                eval_battles_won += 1
                    if "football" in self.args["env"]:
                        assert eval_score_cnt is not None
                        if eval_infos[eval_i][0]["score_reward"] > 0:
                            eval_score_cnt += 1
                    if (
                        "mapdn" in self.args["env"]
                        and eval_infos[eval_i][0]["curr_step"] >= 239
                    ):
                        self.mapdn_percentage_of_v_out_of_control.append(
                            eval_infos[eval_i][0]["percentage_of_v_out_of_control"]
                        )
                        self.mapdn_percentage_of_lower_than_lower_v.append(
                            eval_infos[eval_i][0]["percentage_of_lower_than_lower_v"]
                        )
                        self.mapdn_percentage_of_higher_than_upper_v.append(
                            eval_infos[eval_i][0]["percentage_of_higher_than_upper_v"]
                        )
                        self.mapdn_totally_controllable_ratio.append(
                            eval_infos[eval_i][0]["totally_controllable_ratio"]
                        )
                        self.mapdn_average_voltage_deviation.append(
                            eval_infos[eval_i][0]["average_voltage_deviation"]
                        )
                        self.mapdn_average_voltage.append(
                            eval_infos[eval_i][0]["average_voltage"]
                        )
                        self.mapdn_max_voltage_drop_deviation.append(
                            eval_infos[eval_i][0]["max_voltage_drop_deviation"]
                        )
                        self.mapdn_max_voltage_rise_deviation.append(
                            eval_infos[eval_i][0]["max_voltage_rise_deviation"]
                        )
                        self.mapdn_total_line_loss.append(
                            eval_infos[eval_i][0]["total_line_loss"]
                        )
                        self.mapdn_q_loss.append(eval_infos[eval_i][0]["q_loss"])
                        self.mapdn_destroy.append(eval_infos[eval_i][0]["destroy"])
                        self.mapdn_sum_rewards.append(
                            eval_infos[eval_i][0]["sum_rewards"]
                        )

                    if "mw" in self.args["env"]:
                        episode_xs.append(eval_infos[eval_i][0]["package_x"])
                        self.mw_package_x.append(eval_infos[eval_i][0]["package_x"])
                        if eval_infos[eval_i][0]["curr_step"] >= 999:
                            self.mw_angle_data_new.append(self.mw_max_angles[eval_i])
                            self.mw_delta_angle_new.append(
                                self.mw_max_delta_angles[eval_i]
                            )
                    if "sumo" in self.args["env"]:
                        if self.sumo_max_system_total_waiting_time[eval_i] >= 2000:
                            self.sumo_system_total_waiting_time_new.append(
                                self.sumo_max_system_total_waiting_time[eval_i]
                            )
                    eval_episode_rewards[eval_i].append(
                        np.sum(one_episode_rewards[eval_i], axis=0)
                    )
                    one_episode_rewards[eval_i] = []
                    episode_lens.append(one_episode_len[eval_i].copy())
                    one_episode_len[eval_i] = 0

            # 所有 thread 都完成第一个 episode 后退出
            if all(thread_done_flags):
                # 调用 eval_logger 的 eval_log 回调
                if hasattr(self, "eval_logger"):
                    # 计算完成的 episode 数（等于 thread 数）
                    eval_episode = sum(thread_done_flags)
                    self.eval_logger.eval_log(eval_episode)

                # eval_log returns whether the current model should be saved
                eval_episode_rewards = np.concatenate(
                    [rewards for rewards in eval_episode_rewards if rewards]
                )
                eval_avg_rew = np.mean(eval_episode_rewards)
                self.latest_eval_avg = eval_avg_rew
                eval_avg_len = np.mean(episode_lens)

                self.eval_episode_lens = episode_lens
                self.eval_episode_angles = episode_angles
                self.episode_xs = episode_xs
                if "smac" in self.args["env"]:
                    print(
                        "Eval once win rate is {}, eval once average episode rewards is {}, eval once average episode length is {}.".format(
                            eval_battles_won / eval_episode, eval_avg_rew, eval_avg_len
                        )
                    )
                elif "football" in self.args["env"]:
                    print(
                        "Eval once score rate is {}, eval once average episode rewards is {}, eval once average episode length is {}.".format(
                            eval_score_cnt / eval_episode, eval_avg_rew, eval_avg_len
                        )
                    )
                else:
                    print(
                        f"Eval once average episode reward is {eval_avg_rew}, eval once average episode length is {eval_avg_len}.\n"
                    )
                if "smac" in self.args["env"]:
                    self.log_file.write(
                        ",".join(
                            map(
                                str,
                                [
                                    step,
                                    eval_avg_rew,
                                    eval_avg_len,
                                    eval_battles_won / eval_episode,
                                ],
                            )
                        )
                        + "\n"
                    )
                elif "football" in self.args["env"]:
                    self.log_file.write(
                        ",".join(
                            map(
                                str,
                                [
                                    step,
                                    eval_avg_rew,
                                    eval_avg_len,
                                    eval_score_cnt / eval_episode,
                                ],
                            )
                        )
                        + "\n"
                    )
                else:
                    self.log_file.write(
                        ",".join(map(str, [step, eval_avg_rew, eval_avg_len])) + "\n"
                    )
                self.log_file.flush()
                self.writter.add_scalar(
                    "eval_once_average_episode_rewards", eval_avg_rew, step
                )
                self.writter.add_scalar(
                    "eval_once_average_episode_length", eval_avg_len, step
                )

                import wandb

                try:
                    wandb.log(
                        {
                            "step": step,
                            "eval_once_average_episode_rewards": eval_avg_rew,
                            "eval_once_average_steps": eval_avg_len,
                        }
                    )
                except Exception as e:
                    print(f"Error logging to wandb: {e}")
                break

    @torch.no_grad()
    def eval_every_thread_sync(self, step=0):
        """
        Eval Every Thread Sync 模式：同步分轮运行

        所有 thread 同步完成一轮后才进入下一轮，保证每个 thread 运行相同数量的 episode。
        eval_episodes 配置表示【每个thread】运行的episode数。

        与 eval() 的区别：
        - eval(): 累计所有 thread 的 episode 数达到 eval_episodes 才停止，某个env提前terminate会立刻reset继续
        - eval_every_thread_sync(): 分轮运行，每轮所有thread同步完成后才进入下一轮，保证每个thread运行相同数量的episode
        """
        n_threads = self.algo_args["eval"]["n_eval_rollout_threads"]
        eval_episodes_per_thread = self.algo_args["eval"]["eval_episodes"]

        eval_episode_rewards = []
        one_episode_rewards = []
        for eval_i in range(n_threads):
            one_episode_rewards.append([])
            eval_episode_rewards.append([])
        eval_battles_won = 0
        eval_score_cnt = 0
        episode_lens = []
        episode_xs = []
        episode_angles = [[] for _ in range(n_threads)]
        one_episode_len = np.zeros(n_threads, dtype=np.int32)

        # 跟踪当前轮每个 thread 是否已完成
        round_done_flags = [False] * n_threads
        # 跟踪每个 thread 已完成的 episode 数
        episode_counts = [0] * n_threads

        # define loggers here one env by one env

        # sumo
        self.sumo_system_total_waiting_time = []
        self.sumo_system_total_waiting_time_new = []
        self.sumo_max_system_total_waiting_time = [-1e9 + 7 for _ in range(n_threads)]

        # mapdn
        self.mapdn_percentage_of_v_out_of_control = []
        self.mapdn_percentage_of_lower_than_lower_v = []
        self.mapdn_percentage_of_higher_than_upper_v = []
        self.mapdn_totally_controllable_ratio = []
        self.mapdn_average_voltage_deviation = []
        self.mapdn_average_voltage = []
        self.mapdn_max_voltage_drop_deviation = []
        self.mapdn_max_voltage_rise_deviation = []
        self.mapdn_total_line_loss = []
        self.mapdn_q_loss = []
        self.mapdn_destroy = []
        self.mapdn_sum_rewards = []

        # mw
        self.mw_angles = [[] for _ in range(n_threads)]
        self.mw_package_x = []
        self.mw_delta_angles = []
        self.mw_max_angles = [-1e9 + 7 for _ in range(n_threads)]
        self.mw_max_delta_angles = [-1e9 + 7 for _ in range(n_threads)]
        self.mw_angle_data_new = []
        self.mw_delta_angle_new = []

        # for all llms
        self.llm_token_usage = []
        self.llm_time_usage = []

        cur_step = 0

        assert self.eval_envs is not None
        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        # 初始化 eval_logger（hack：设置 episode 为 0，因为 Off-Policy 训练阶段没有 episode 概念）
        if hasattr(self, "eval_logger"):
            self.eval_logger.episode = 0
            self.eval_logger.eval_init()

        while True:
            cur_step += 1
            eval_actions = self.get_actions(
                eval_obs, available_actions=eval_available_actions, add_random=False
            )
            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)

            # 调用 eval_logger 的 per_step 回调
            if hasattr(self, "eval_logger"):
                eval_data = (
                    eval_obs,
                    eval_share_obs,
                    eval_rewards,
                    eval_dones,
                    eval_infos,
                    eval_available_actions,
                )
                # 构造 active_mask：只对当前轮未完成的 thread 收集数据
                active_mask = [not done for done in round_done_flags]
                self.eval_logger.eval_per_step(eval_data, active_mask=active_mask)

            # 只记录当前轮未完成的 thread 的数据
            for eval_i in range(n_threads):
                if not round_done_flags[eval_i]:
                    one_episode_rewards[eval_i].append(eval_rewards[eval_i])
                    if "mw" in self.args["env"]:
                        self.mw_angles[eval_i].append(
                            eval_infos[eval_i][0]["package_angle"]
                        )
                        self.mw_max_angles[eval_i] = max(
                            self.mw_max_angles[eval_i],
                            eval_infos[eval_i][0]["package_angle"],
                        )
                        if len(self.mw_angles[eval_i]) > 1:
                            self.mw_delta_angles.append(
                                abs(
                                    self.mw_angles[eval_i][-1]
                                    - self.mw_angles[eval_i][-2]
                                )
                            )
                            self.mw_max_delta_angles[eval_i] = max(
                                self.mw_max_delta_angles[eval_i],
                                self.mw_delta_angles[-1],
                            )

                    if "sumo" in self.args["env"]:
                        self.sumo_system_total_waiting_time.append(
                            eval_infos[eval_i][0]["system_total_waiting_time"]
                        )
                        self.sumo_max_system_total_waiting_time[eval_i] = max(
                            self.sumo_max_system_total_waiting_time[eval_i],
                            eval_infos[eval_i][0]["system_total_waiting_time"],
                        )
                    if "llm" in self.args["env"]:
                        self.llm_token_usage.append(
                            eval_infos[eval_i][0]["llm_token_usage"]
                        )
                        self.llm_time_usage.append(
                            eval_infos[eval_i][0]["llm_time_usage"]
                        )

            # 只对未完成的 thread 增加步数
            for eval_i in range(n_threads):
                if not round_done_flags[eval_i]:
                    one_episode_len[eval_i] += 1

            eval_dones_env = np.all(eval_dones, axis=1)

            # 记录当前轮【首次】完成的 thread（忽略等待期间的重复done）
            for eval_i in range(n_threads):
                if eval_dones_env[eval_i] and not round_done_flags[eval_i]:
                    round_done_flags[eval_i] = True
                    # 注意：这里不立即调用 eval_thread_done，而是等所有 thread 完成后再批量调用
                    if "smac" in self.args["env"]:
                        assert eval_battles_won is not None
                        if "v2" in self.args["env"]:
                            if eval_infos[eval_i][0]["battle_won"]:
                                eval_battles_won += 1
                        else:
                            if eval_infos[eval_i][0]["won"]:
                                eval_battles_won += 1
                    if "football" in self.args["env"]:
                        assert eval_score_cnt is not None
                        if eval_infos[eval_i][0]["score_reward"] > 0:
                            eval_score_cnt += 1
                    if (
                        "mapdn" in self.args["env"]
                        and eval_infos[eval_i][0]["curr_step"] >= 239
                    ):
                        self.mapdn_percentage_of_v_out_of_control.append(
                            eval_infos[eval_i][0]["percentage_of_v_out_of_control"]
                        )
                        self.mapdn_percentage_of_lower_than_lower_v.append(
                            eval_infos[eval_i][0]["percentage_of_lower_than_lower_v"]
                        )
                        self.mapdn_percentage_of_higher_than_upper_v.append(
                            eval_infos[eval_i][0]["percentage_of_higher_than_upper_v"]
                        )
                        self.mapdn_totally_controllable_ratio.append(
                            eval_infos[eval_i][0]["totally_controllable_ratio"]
                        )
                        self.mapdn_average_voltage_deviation.append(
                            eval_infos[eval_i][0]["average_voltage_deviation"]
                        )
                        self.mapdn_average_voltage.append(
                            eval_infos[eval_i][0]["average_voltage"]
                        )
                        self.mapdn_max_voltage_drop_deviation.append(
                            eval_infos[eval_i][0]["max_voltage_drop_deviation"]
                        )
                        self.mapdn_max_voltage_rise_deviation.append(
                            eval_infos[eval_i][0]["max_voltage_rise_deviation"]
                        )
                        self.mapdn_total_line_loss.append(
                            eval_infos[eval_i][0]["total_line_loss"]
                        )
                        self.mapdn_q_loss.append(eval_infos[eval_i][0]["q_loss"])
                        self.mapdn_destroy.append(eval_infos[eval_i][0]["destroy"])
                        self.mapdn_sum_rewards.append(
                            eval_infos[eval_i][0]["sum_rewards"]
                        )

                    if "mw" in self.args["env"]:
                        episode_xs.append(eval_infos[eval_i][0]["package_x"])
                        self.mw_package_x.append(eval_infos[eval_i][0]["package_x"])
                        if eval_infos[eval_i][0]["curr_step"] >= 999:
                            self.mw_angle_data_new.append(self.mw_max_angles[eval_i])
                            self.mw_delta_angle_new.append(
                                self.mw_max_delta_angles[eval_i]
                            )
                    if "sumo" in self.args["env"]:
                        if self.sumo_max_system_total_waiting_time[eval_i] >= 2000:
                            self.sumo_system_total_waiting_time_new.append(
                                self.sumo_max_system_total_waiting_time[eval_i]
                            )
                    eval_episode_rewards[eval_i].append(
                        np.sum(one_episode_rewards[eval_i], axis=0)
                    )
                    one_episode_rewards[eval_i] = []
                    episode_lens.append(one_episode_len[eval_i].copy())
                    one_episode_len[eval_i] = 0

            # 检查当前轮是否所有 thread 都完成
            if all(round_done_flags):
                # 当前轮结束，批量调用 logger callback
                if hasattr(self, "eval_logger"):
                    for eval_i in range(n_threads):
                        self.eval_logger.eval_thread_done(eval_i)

                # 当前轮结束，更新 episode 计数
                for eval_i in range(n_threads):
                    episode_counts[eval_i] += 1

                # 检查是否达到目标 episode 数
                if all(count >= eval_episodes_per_thread for count in episode_counts):
                    # 调用 eval_logger 的 eval_log 回调
                    if hasattr(self, "eval_logger"):
                        total_episodes = sum(episode_counts)
                        self.eval_logger.eval_log(total_episodes)

                    # 计算最终统计
                    eval_episode_rewards = np.concatenate(
                        [rewards for rewards in eval_episode_rewards if rewards]
                    )
                    eval_avg_rew = np.mean(eval_episode_rewards)
                    self.latest_eval_avg = eval_avg_rew
                    eval_avg_len = np.mean(episode_lens)

                    self.eval_episode_lens = episode_lens
                    self.eval_episode_angles = episode_angles
                    self.episode_xs = episode_xs

                    total_episodes = sum(episode_counts)
                    if "smac" in self.args["env"]:
                        print(
                            "Eval every thread sync win rate is {}, eval every thread sync average episode rewards is {}, eval every thread sync average episode length is {}.".format(
                                eval_battles_won / total_episodes,
                                eval_avg_rew,
                                eval_avg_len,
                            )
                        )
                    elif "football" in self.args["env"]:
                        print(
                            "Eval every thread sync score rate is {}, eval every thread sync average episode rewards is {}, eval every thread sync average episode length is {}.".format(
                                eval_score_cnt / total_episodes,
                                eval_avg_rew,
                                eval_avg_len,
                            )
                        )
                    else:
                        print(
                            f"Eval every thread sync average episode reward is {eval_avg_rew}, eval every thread sync average episode length is {eval_avg_len}.\n"
                        )
                    if "smac" in self.args["env"]:
                        self.log_file.write(
                            ",".join(
                                map(
                                    str,
                                    [
                                        step,
                                        eval_avg_rew,
                                        eval_avg_len,
                                        eval_battles_won / total_episodes,
                                    ],
                                )
                            )
                            + "\n"
                        )
                    elif "football" in self.args["env"]:
                        self.log_file.write(
                            ",".join(
                                map(
                                    str,
                                    [
                                        step,
                                        eval_avg_rew,
                                        eval_avg_len,
                                        eval_score_cnt / total_episodes,
                                    ],
                                )
                            )
                            + "\n"
                        )
                    else:
                        self.log_file.write(
                            ",".join(map(str, [step, eval_avg_rew, eval_avg_len]))
                            + "\n"
                        )
                    self.log_file.flush()
                    self.writter.add_scalar(
                        "eval_every_thread_sync_average_episode_rewards",
                        eval_avg_rew,
                        step,
                    )
                    self.writter.add_scalar(
                        "eval_every_thread_sync_average_episode_length",
                        eval_avg_len,
                        step,
                    )

                    import wandb

                    try:
                        wandb.log(
                            {
                                "step": step,
                                "eval_every_thread_sync_average_episode_rewards": eval_avg_rew,
                                "eval_every_thread_sync_average_steps": eval_avg_len,
                            }
                        )
                    except Exception as e:
                        print(f"Error logging to wandb: {e}")
                    break

                # 重置当前轮标志，进入下一轮
                round_done_flags = [False] * n_threads

    @torch.no_grad()
    def render(self, render_mode="human"):
        """
        渲染模型

        根据 env_num 自动选择串行或并行模式：
        - env_num == 1: 串行模式（原有逻辑）
        - env_num > 1: 并行模式（多环境同时运行）
        """
        print("start rendering")

        # 根据环境数量选择模式
        if self.env_num > 1 and not self.manual_expand_dims:
            # 并行模式：多个环境同时运行
            return self._render_parallel(render_mode)
        else:
            # 串行模式：保持原有逻辑
            return self._render_serial(render_mode)

    @torch.no_grad()
    def _render_serial(self, render_mode="human"):
        """串行渲染（原有逻辑）"""
        render_rgb_array = []
        reward_arr = []
        if self.manual_expand_dims:
            # this env needs manual expansion of the num_of_parallel_envs dimension
            for _ in range(self.algo_args["render"]["render_episodes"]):
                episode_rgb_array = []
                eval_obs, _, eval_available_actions = self.envs.reset()
                eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                eval_available_actions = np.array([eval_available_actions])
                rewards = 0
                while True:
                    eval_actions = self.get_actions(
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
                    ) = self.envs.step(eval_actions[0])
                    rewards += eval_rewards[0][0]
                    eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                    eval_available_actions = np.array([eval_available_actions])
                    if self.manual_render:
                        if render_mode == "rgb_array":
                            episode_rgb_array.append(self.envs.render())
                        else:
                            self.envs.render()
                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0]:
                        print(f"total reward of this episode: {rewards}")
                        reward_arr.append(rewards)
                        break
                render_rgb_array.append(episode_rgb_array)
        else:
            # this env does not need manual expansion of the num_of_parallel_envs dimension
            # such as dexhands, which instantiates a parallel env of 64 pair of hands
            for _ in range(self.algo_args["render"]["render_episodes"]):
                episode_rgb_array = []
                eval_obs, _, eval_available_actions = self.envs.reset()
                rewards = 0
                while True:
                    eval_actions = self.get_actions(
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
                    ) = self.envs.step(eval_actions)
                    rewards += eval_rewards[0][0][0]
                    if self.manual_render:
                        if render_mode == "rgb_array":
                            episode_rgb_array.append(self.envs.render())
                        else:
                            self.envs.render()
                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0][0]:
                        print(f"total reward of this episode: {rewards}")
                        break
                render_rgb_array.append(episode_rgb_array)
        if "smac" in self.args["env"]:  # replay for smac, no rendering
            if "v2" in self.args["env"]:
                self.envs.env.save_replay()
            else:
                self.envs.save_replay()
        if render_mode == "rgb_array":
            return render_rgb_array, reward_arr
        else:
            return None

    @torch.no_grad()
    def _render_parallel(self, render_mode="human"):
        """
        并行渲染多个 episode

        使用 VecEnv 同时运行多个环境实例，显著提升批量生成速度。
        采用"等待同步"策略：所有环境完成当前 episode 后再开始下一批。
        """
        total_episodes = self.algo_args["render"]["render_episodes"]
        n_batches = (total_episodes + self.env_num - 1) // self.env_num

        print(
            f"Parallel render: {total_episodes} episodes, "
            f"{self.env_num} envs, {n_batches} batches"
        )

        all_rgb_arrays = []
        all_rewards = []
        episode_counter = 0

        for batch_idx in range(n_batches):
            # 计算本批次实际需要的 episode 数量
            remaining = total_episodes - episode_counter
            batch_size = min(self.env_num, remaining)

            batch_frames, batch_rewards = self._render_batch(render_mode)

            # 只取需要的数量
            all_rgb_arrays.extend(batch_frames[:batch_size])
            all_rewards.extend(batch_rewards[:batch_size])
            episode_counter += batch_size

        if render_mode == "rgb_array":
            return all_rgb_arrays, all_rewards
        else:
            return None

    @torch.no_grad()
    def _render_batch(self, render_mode):
        """
        运行一批并行 episode，等待所有环境完成

        :param render_mode: 渲染模式 ("rgb_array" 或 "human")
        :return: (frames_list, rewards_list)
        """
        # 重置所有环境
        eval_obs, _, eval_available_actions = self.envs.reset()

        # 每个环境独立追踪
        episode_frames = [[] for _ in range(self.env_num)]
        episode_rewards = [0.0 for _ in range(self.env_num)]
        done_flags = [False] * self.env_num
        step_counts = [0] * self.env_num

        while not all(done_flags):
            # 获取动作
            eval_actions = self.get_actions(
                eval_obs,
                available_actions=eval_available_actions,
                add_random=False,
            )

            # Step 所有环境
            (
                eval_obs,
                _,
                eval_rewards,
                eval_dones,
                _,
                eval_available_actions,
            ) = self.envs.step(eval_actions)

            # 收集帧和奖励（只收集未完成的环境）
            if render_mode == "rgb_array" and self.manual_render:
                frames = self.envs.get_images()  # type: ignore[union-attr]
                for env_idx in range(self.env_num):
                    if not done_flags[env_idx]:
                        episode_frames[env_idx].append(frames[env_idx])
                        episode_rewards[env_idx] += float(eval_rewards[env_idx][0][0])
                        step_counts[env_idx] += 1
            elif not done_flags[0]:
                # human 模式：只渲染第一个环境
                self.envs.render()

            # 更新 done 标志
            for env_idx in range(self.env_num):
                if not done_flags[env_idx] and np.all(eval_dones[env_idx]):
                    done_flags[env_idx] = True
                    print(
                        f"Episode done: reward={episode_rewards[env_idx]:.2f}, "
                        f"steps={step_counts[env_idx]}"
                    )

        return episode_frames, episode_rewards

    def restore(self):
        """Restore the model"""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].restore(self.algo_args["train"]["model_dir"], agent_id)
        if not self.algo_args["render"]["use_render"]:
            self.critic.restore(self.algo_args["train"]["model_dir"])
            if self.value_normalizer is not None:
                value_normalizer_state_dict = torch.load(
                    str(self.algo_args["train"]["model_dir"])
                    + "/value_normalizer"
                    + ".pt"
                )
                self.value_normalizer.load_state_dict(value_normalizer_state_dict)

    def save(self, save_dir=None):
        """Save the model."""
        save_dir = self.save_dir if save_dir is None else save_dir
        for agent_id in range(self.num_agents):
            self.actor[agent_id].save(save_dir, agent_id)
        self.critic.save(save_dir)
        if self.value_normalizer is not None:
            torch.save(
                self.value_normalizer.state_dict(),
                str(save_dir) + "/value_normalizer" + ".pt",
            )

    def close(self):
        """Close environment, writter, and log file."""
        # post process
        if self.algo_args["render"]["use_render"]:
            self.envs.close()
        else:
            self.envs.close()
            if self.algo_args["eval"]["use_eval"] and self.eval_envs is not self.envs:
                self.eval_envs.close()
            self.writter.export_scalars_to_json(str(self.log_dir + "/summary.json"))
            self.writter.close()
            self.log_file.close()
            # 关闭 eval_logger
            if hasattr(self, "eval_logger"):
                self.eval_logger.close()
