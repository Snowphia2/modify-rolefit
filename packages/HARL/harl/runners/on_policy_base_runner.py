"""Base runner for on-policy algorithms."""

import time
from harl.common.base_logger import BaseLogger
import numpy as np
import torch
import setproctitle
from harl.common.valuenorm import ValueNorm
from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
from harl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP
from harl.common.buffers.on_policy_critic_buffer_fp import OnPolicyCriticBufferFP
from harl.algorithms.actors import ALGO_REGISTRY
from harl.algorithms.critics.v_critic import VCritic
from harl.utils.trans_tools import _t2n
from harl.utils.envs_tools import (
    make_eval_env,
    make_train_env,
    make_render_env,
    set_seed,
    get_num_agents,
)
from harl.utils.models_tools import init_device
from harl.utils.configs_tools import init_dir, save_config
from harl.envs import LOGGER_REGISTRY


class OnPolicyBaseRunner:
    """Base runner for on-policy algorithms."""

    logger: BaseLogger

    def __init__(self, args, algo_args, env_args):
        """Initialize the OnPolicyBaseRunner class.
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
            self.logger = get_logger(__name__)  # type: ignore
            print("common_logger 已安装")
        except ImportError:
            # 如果 common_logger 未安装，使用标准 logging
            print("common_logger 未安装")
            import logging

            logging.basicConfig(level=logging.INFO)
            self.logger = logging.getLogger(__name__)  # type: ignore

        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args

        self.best_eval = None

        self.hidden_sizes = algo_args["model"]["hidden_sizes"]
        self.rnn_hidden_size = self.hidden_sizes[-1]
        self.recurrent_n = algo_args["model"]["recurrent_n"]
        self.action_aggregation = algo_args["algo"]["action_aggregation"]
        self.state_type = env_args.get("state_type", "EP")
        self.share_param = algo_args["algo"]["share_param"]
        self.fixed_order = algo_args["algo"]["fixed_order"]
        set_seed(algo_args["seed"])
        self.logger.debug("seed: %s", algo_args["seed"])
        self.device = init_device(algo_args["device"])
        if not self.algo_args["render"]["use_render"]:  # train, not render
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
        # set the title of the process
        setproctitle.setproctitle(
            str(args["algo"]) + "-" + str(args["env"]) + "-" + str(args["exp_name"])
        )

        # set the config of env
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
            assert self.envs is not None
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
        self.num_agents: int = get_num_agents(args["env"], env_args, self.envs) or 3

        # Render 数据收集器（可选）
        self._render_collector = None

        # print("share_observation_space: ", self.envs.share_observation_space)
        # print("observation_space: ", self.envs.observation_space)
        # print("action_space: ", self.envs.action_space)

        # actor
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

        if self.algo_args["render"]["use_render"] is False:  # train, not render
            self.actor_buffer = []
            for agent_id in range(self.num_agents):
                ac_bu = OnPolicyActorBuffer(
                    {**algo_args["train"], **algo_args["model"]},
                    self.envs.observation_space[agent_id],
                    self.envs.action_space[agent_id],
                )
                self.actor_buffer.append(ac_bu)

            share_observation_space = self.envs.share_observation_space[0]
            self.critic = VCritic(
                {**algo_args["model"], **algo_args["algo"]},
                share_observation_space,
                device=self.device,
            )
            if self.state_type == "EP":
                # EP stands for Environment Provided, as phrased by MAPPO paper.
                # In EP, the global states for all agents are the same.
                self.critic_buffer = OnPolicyCriticBufferEP(
                    {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                    share_observation_space,
                )
            elif self.state_type == "FP":
                # FP stands for Feature Pruned, as phrased by MAPPO paper.
                # In FP, the global states for all agents are different, and thus needs the dimension of the number of agents.
                self.critic_buffer = OnPolicyCriticBufferFP(
                    {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
                    share_observation_space,
                    self.num_agents,
                )
            else:
                raise NotImplementedError

            if self.algo_args["train"]["use_valuenorm"] is True:
                self.value_normalizer = ValueNorm(1, device=self.device)
            else:
                self.value_normalizer = None

            self.logger = LOGGER_REGISTRY[args["env"]](
                args, algo_args, env_args, self.num_agents, self.writter, self.run_dir
            )
        if self.algo_args["train"].get("model_dir", None) is not None:  # restore model
            self.restore()

    def run(self):
        """Run the training (or rendering) pipeline."""
        assert self.eval_envs is not None
        if self.algo_args["render"]["use_render"] is True:
            self.render()
            return
        self.logger.info("start running")
        self.warmup()

        episodes = (
            int(self.algo_args["train"]["num_env_steps"])
            // self.algo_args["train"]["episode_length"]
            // self.algo_args["train"]["n_rollout_threads"]
        )

        self.logger.init(episodes)  # logger callback at the beginning of training

        for episode in range(1, episodes + 1):
            if self.algo_args["train"][
                "use_linear_lr_decay"
            ]:  # linear decay of learning rate
                if self.share_param:
                    self.actor[0].lr_decay(episode, episodes)
                else:
                    for agent_id in range(self.num_agents):
                        self.actor[agent_id].lr_decay(episode, episodes)
                self.critic.lr_decay(episode, episodes)

            self.logger.episode_init(
                episode
            )  # logger callback at the beginning of each episode

            self.prep_rollout()  # change to eval mode
            for step in range(self.algo_args["train"]["episode_length"]):
                # Sample actions from actors and values from critics
                (
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                ) = self.collect(step)
                # actions: (n_threads, n_agents, action_dim)
                (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                ) = self.envs.step(actions)
                # obs: (n_threads, n_agents, obs_dim)
                # share_obs: (n_threads, n_agents, share_obs_dim)
                # rewards: (n_threads, n_agents, 1)
                # dones: (n_threads, n_agents)
                # infos: (n_threads)
                # available_actions: (n_threads, ) of None or (n_threads, n_agents, action_number)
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

                self.logger.per_step(data)  # logger callback at each step

                self.insert(data)  # insert data into buffer

            # compute return and update network
            self.compute()
            self.prep_training()  # change to train mode

            actor_train_infos, critic_train_info = self.train()

            # log information
            if episode % self.algo_args["train"]["log_interval"] == 0:
                self.logger.episode_log(
                    actor_train_infos,
                    critic_train_info,
                    self.actor_buffer,
                    self.critic_buffer,
                )

            # eval
            if episode % self.algo_args["train"]["eval_interval"] == 0:
                if self.algo_args["eval"]["use_eval"]:
                    self.prep_rollout()
                    self.eval()
                    if self.best_eval is None:
                        self.best_eval = -1e9 + 7
                    # eval_episode_rewards 已在 logger.eval_log() 中被展平为一维数组
                    # 无需再次 concatenate，直接计算均值即可
                    eval_result = np.mean(self.logger.eval_episode_rewards)
                    if eval_result > self.best_eval:
                        print("New Best Reward! Saving...")
                        self.save()
                        self.best_eval = eval_result
                else:
                    self.save()

            self.after_update()

    def warmup(self):
        """Warm up the replay buffer."""
        # reset env
        obs, share_obs, available_actions = self.envs.reset()
        # replay buffer
        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].obs[0] = obs[:, agent_id].copy()
            if self.actor_buffer[agent_id].available_actions is not None:
                self.actor_buffer[agent_id].available_actions[0] = available_actions[
                    :, agent_id
                ].copy()
        if self.state_type == "EP":
            self.critic_buffer.share_obs[0] = share_obs[:, 0].copy()
        elif self.state_type == "FP":
            self.critic_buffer.share_obs[0] = share_obs.copy()

    @torch.no_grad()
    def collect(self, step):
        """Collect actions and values from actors and critics.
        Args:
            step: step in the episode.
        Returns:
            values, actions, action_log_probs, rnn_states, rnn_states_critic
        """
        # collect actions, action_log_probs, rnn_states from n actors
        action_collector = []
        action_log_prob_collector = []
        rnn_state_collector = []
        for agent_id in range(self.num_agents):
            action, action_log_prob, rnn_state = self.actor[agent_id].get_actions(
                self.actor_buffer[agent_id].obs[step],
                self.actor_buffer[agent_id].rnn_states[step],
                self.actor_buffer[agent_id].masks[step],
                self.actor_buffer[agent_id].available_actions[step]
                if self.actor_buffer[agent_id].available_actions is not None
                else None,
            )
            action_collector.append(_t2n(action))
            action_log_prob_collector.append(_t2n(action_log_prob))
            rnn_state_collector.append(_t2n(rnn_state))
        # (n_agents, n_threads, dim) -> (n_threads, n_agents, dim)
        actions = np.array(action_collector).transpose(1, 0, 2)
        action_log_probs = np.array(action_log_prob_collector).transpose(1, 0, 2)
        rnn_states = np.array(rnn_state_collector).transpose(1, 0, 2, 3)

        # collect values, rnn_states_critic from 1 critic
        if self.state_type == "EP":
            value, rnn_state_critic = self.critic.get_values(
                self.critic_buffer.share_obs[step],
                self.critic_buffer.rnn_states_critic[step],
                self.critic_buffer.masks[step],
            )
            # (n_threads, dim)
            values = _t2n(value)
            rnn_states_critic = _t2n(rnn_state_critic)
        elif self.state_type == "FP":
            value, rnn_state_critic = self.critic.get_values(
                np.concatenate(self.critic_buffer.share_obs[step]),
                np.concatenate(self.critic_buffer.rnn_states_critic[step]),
                np.concatenate(self.critic_buffer.masks[step]),
            )  # concatenate (n_threads, n_agents, dim) into (n_threads * n_agents, dim)
            # split (n_threads * n_agents, dim) into (n_threads, n_agents, dim)
            values = np.array(
                np.split(_t2n(value), self.algo_args["train"]["n_rollout_threads"])
            )
            rnn_states_critic = np.array(
                np.split(
                    _t2n(rnn_state_critic), self.algo_args["train"]["n_rollout_threads"]
                )
            )
        else:
            self.logger.warning("State type not implemented: %s", self.state_type)
            values = []
            rnn_states_critic = []

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        """Insert data into buffer."""
        (
            obs,  # (n_threads, n_agents, obs_dim)
            share_obs,  # (n_threads, n_agents, share_obs_dim)
            rewards,  # (n_threads, n_agents, 1)
            dones,  # (n_threads, n_agents)
            infos,  # type: list, shape: (n_threads, n_agents)
            available_actions,  # (n_threads, ) of None or (n_threads, n_agents, action_number)
            values,  # EP: (n_threads, dim), FP: (n_threads, n_agents, dim)
            actions,  # (n_threads, n_agents, action_dim)
            action_log_probs,  # (n_threads, n_agents, action_dim)
            rnn_states,  # (n_threads, n_agents, dim)
            rnn_states_critic,  # EP: (n_threads, dim), FP: (n_threads, n_agents, dim)
        ) = data

        dones_env = np.all(dones, axis=1)  # if all agents are done, then env is done
        rnn_states[dones_env] = (
            np.zeros(  # if env is done, then reset rnn_state to all zero
                (
                    (dones_env).sum(),
                    self.num_agents,
                    self.recurrent_n,
                    self.rnn_hidden_size,
                ),
                dtype=np.float32,
            )
        )

        # If env is done, then reset rnn_state_critic to all zero
        if self.state_type == "EP":
            rnn_states_critic[dones_env] = np.zeros(
                ((dones_env).sum(), self.recurrent_n, self.rnn_hidden_size),
                dtype=np.float32,
            )
        elif self.state_type == "FP":
            rnn_states_critic[dones_env] = np.zeros(
                (
                    (dones_env).sum(),
                    self.num_agents,
                    self.recurrent_n,
                    self.rnn_hidden_size,
                ),
                dtype=np.float32,
            )

        # masks use 0 to mask out threads that just finish.
        # this is used for denoting at which point should rnn state be reset
        masks = np.ones(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )
        masks[dones_env] = np.zeros(
            ((dones_env).sum(), self.num_agents, 1), dtype=np.float32
        )

        # active_masks use 0 to mask out agents that have died
        active_masks = np.ones(
            (self.algo_args["train"]["n_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )
        active_masks[dones] = np.zeros(((dones).sum(), 1), dtype=np.float32)
        active_masks[dones_env] = np.ones(
            ((dones_env).sum(), self.num_agents, 1), dtype=np.float32
        )

        # bad_masks use 0 to denote truncation and 1 to denote termination
        if self.state_type == "EP":
            bad_masks = np.array(
                [
                    [0.0]
                    if "bad_transition" in info[0].keys() and info[0]["bad_transition"]
                    else [1.0]
                    for info in infos
                ]
            )
        elif self.state_type == "FP":
            bad_masks = np.array(
                [
                    [
                        [0.0]
                        if "bad_transition" in info[agent_id].keys()
                        and info[agent_id]["bad_transition"]
                        else [1.0]
                        for agent_id in range(self.num_agents)
                    ]
                    for info in infos
                ]
            )
        else:
            bad_masks = []
            self.logger.warning("Bad masks not implemented: %s", self.state_type)

        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].insert(
                obs[:, agent_id],
                rnn_states[:, agent_id],
                actions[:, agent_id],
                action_log_probs[:, agent_id],
                masks[:, agent_id],
                active_masks[:, agent_id],
                available_actions[:, agent_id]
                if available_actions[0] is not None
                else None,
            )

        if self.state_type == "EP":
            self.critic_buffer.insert(
                share_obs[:, 0],
                rnn_states_critic,
                values,
                rewards[:, 0],
                masks[:, 0],
                bad_masks,
            )
        elif self.state_type == "FP":
            self.critic_buffer.insert(
                share_obs, rnn_states_critic, values, rewards, masks, bad_masks
            )

    @torch.no_grad()
    def compute(self):
        """Compute returns and advantages.
        Compute critic evaluation of the last state,
        and then let buffer compute returns, which will be used during training.
        """
        if self.state_type == "EP":
            next_value, _ = self.critic.get_values(
                self.critic_buffer.share_obs[-1],
                self.critic_buffer.rnn_states_critic[-1],
                self.critic_buffer.masks[-1],
            )
            next_value = _t2n(next_value)
        elif self.state_type == "FP":
            next_value, _ = self.critic.get_values(
                np.concatenate(self.critic_buffer.share_obs[-1]),
                np.concatenate(self.critic_buffer.rnn_states_critic[-1]),
                np.concatenate(self.critic_buffer.masks[-1]),
            )
            next_value = np.array(
                np.split(_t2n(next_value), self.algo_args["train"]["n_rollout_threads"])
            )
        else:
            next_value = []
            self.logger.warning("Next value not implemented: %s", self.state_type)
        self.critic_buffer.compute_returns(next_value, self.value_normalizer)

    def train(self):
        """Train the model."""
        raise NotImplementedError

    def after_update(self):
        """Do the necessary data operations after an update.
        After an update, copy the data at the last step to the first position of the buffer.
        This will be used for then generating new actions.
        """
        for agent_id in range(self.num_agents):
            self.actor_buffer[agent_id].after_update()
        self.critic_buffer.after_update()

    @torch.no_grad()
    def eval(self):
        """Evaluate the model."""
        assert self.eval_envs is not None
        self.logger.eval_init()  # logger callback at the beginning of evaluation
        eval_episode = 0

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros(
            (
                self.algo_args["eval"]["n_eval_rollout_threads"],
                self.num_agents,
                self.recurrent_n,
                self.rnn_hidden_size,
            ),
            dtype=np.float32,
        )
        eval_masks = np.ones(
            (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )

        while True:
            eval_actions_collector = []
            for agent_id in range(self.num_agents):
                eval_actions, temp_rnn_state = self.actor[agent_id].act(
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

            assert self.eval_envs is not None
            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            eval_data = (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            )
            # if "mw" in self.args["env"]:
            #     thru_lidar_obs = [
            #         env.get_thru_lidar_obs() for env in self.eval_envs.envs
            #     ]
            #     self.logger.eval_per_step(eval_data, thru_lidar_obs)
            # else:
            self.logger.eval_per_step(eval_data)
            # logger callback at each step of evaluation

            eval_dones_env = np.all(eval_dones, axis=1)

            eval_rnn_states[eval_dones_env] = (
                np.zeros(  # if env is done, then reset rnn_state to all zero
                    (
                        (eval_dones_env).sum(),
                        self.num_agents,
                        self.recurrent_n,
                        self.rnn_hidden_size,
                    ),
                    dtype=np.float32,
                )
            )

            eval_masks = np.ones(
                (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
                dtype=np.float32,
            )
            eval_masks[eval_dones_env] = np.zeros(
                ((eval_dones_env).sum(), self.num_agents, 1), dtype=np.float32
            )

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                if eval_dones_env[eval_i]:
                    eval_episode += 1
                    self.logger.eval_thread_done(
                        eval_i
                    )  # logger callback when an episode is done

            if eval_episode >= self.algo_args["eval"]["eval_episodes"]:
                self.logger.eval_log(
                    eval_episode
                )  # logger callback at the end of evaluation
                break

    @torch.no_grad()
    def eval_once(self):
        """
        Eval Once 模式：每个 thread 只执行一个 episode

        与 eval() 的区别：
        - eval(): 累计所有 thread 的 episode 数达到 eval_episodes 才停止
        - eval_once(): 每个 thread 完成第一个 episode 后就停止
        """
        assert self.eval_envs is not None
        self.logger.eval_init()  # logger callback at the beginning of evaluation

        # 跟踪每个 thread 是否已完成第一个 episode
        thread_done_flags = [False] * self.algo_args["eval"]["n_eval_rollout_threads"]

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros(
            (
                self.algo_args["eval"]["n_eval_rollout_threads"],
                self.num_agents,
                self.recurrent_n,
                self.rnn_hidden_size,
            ),
            dtype=np.float32,
        )
        eval_masks = np.ones(
            (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )

        while not all(thread_done_flags):
            eval_actions_collector = []
            for agent_id in range(self.num_agents):
                eval_actions, temp_rnn_state = self.actor[agent_id].act(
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

            assert self.eval_envs is not None
            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            eval_data = (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            )
            self.logger.eval_per_step(eval_data)
            # logger callback at each step of evaluation

            eval_dones_env = np.all(eval_dones, axis=1)

            eval_rnn_states[eval_dones_env] = (
                np.zeros(  # if env is done, then reset rnn_state to all zero
                    (
                        (eval_dones_env).sum(),
                        self.num_agents,
                        self.recurrent_n,
                        self.rnn_hidden_size,
                    ),
                    dtype=np.float32,
                )
            )

            eval_masks = np.ones(
                (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
                dtype=np.float32,
            )
            eval_masks[eval_dones_env] = np.zeros(
                ((eval_dones_env).sum(), self.num_agents, 1), dtype=np.float32
            )

            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                if eval_dones_env[eval_i] and not thread_done_flags[eval_i]:
                    # 第一次完成，标记为 done
                    thread_done_flags[eval_i] = True
                    self.logger.eval_thread_done(
                        eval_i
                    )  # logger callback when an episode is done

            # 所有 thread 都完成第一个 episode 后退出
            if all(thread_done_flags):
                break

        # 计算完成的 episode 数（等于 thread 数）
        eval_episode = sum(thread_done_flags)
        self.logger.eval_log(eval_episode)  # logger callback at the end of evaluation

    @torch.no_grad()
    def eval_every_thread_sync(self):
        """
        Eval Every Thread Sync 模式：同步分轮运行

        所有 thread 同步完成一轮后才进入下一轮，保证每个 thread 运行相同数量的 episode。
        eval_episodes 配置表示【每个thread】运行的episode数。

        与 eval() 的区别：
        - eval(): 累计所有 thread 的 episode 数达到 eval_episodes 才停止，某个env提前terminate会立刻reset继续
        - eval_every_thread_sync(): 分轮运行，每轮所有thread同步完成后才进入下一轮，保证每个thread运行相同数量的episode
        """
        assert self.eval_envs is not None
        self.logger.eval_init()  # logger callback at the beginning of evaluation

        n_threads = self.algo_args["eval"]["n_eval_rollout_threads"]
        eval_episodes_per_thread = self.algo_args["eval"]["eval_episodes"]

        # 跟踪当前轮每个 thread 是否已完成
        round_done_flags = [False] * n_threads
        # 跟踪每个 thread 已完成的 episode 数
        episode_counts = [0] * n_threads

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros(
            (
                self.algo_args["eval"]["n_eval_rollout_threads"],
                self.num_agents,
                self.recurrent_n,
                self.rnn_hidden_size,
            ),
            dtype=np.float32,
        )
        eval_masks = np.ones(
            (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
            dtype=np.float32,
        )

        while True:
            eval_actions_collector = []
            for agent_id in range(self.num_agents):
                eval_actions, temp_rnn_state = self.actor[agent_id].act(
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

            assert self.eval_envs is not None
            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = self.eval_envs.step(eval_actions)
            eval_data = (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            )
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            # 构造 active_mask：当前轮未完成的 thread 为 True
            # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
            active_mask = [not done for done in round_done_flags]
            self.logger.eval_per_step(eval_data, active_mask=active_mask)
            # logger callback at each step of evaluation

            eval_dones_env = np.all(eval_dones, axis=1)

            eval_rnn_states[eval_dones_env] = (
                np.zeros(  # if env is done, then reset rnn_state to all zero
                    (
                        (eval_dones_env).sum(),
                        self.num_agents,
                        self.recurrent_n,
                        self.rnn_hidden_size,
                    ),
                    dtype=np.float32,
                )
            )

            eval_masks = np.ones(
                (self.algo_args["eval"]["n_eval_rollout_threads"], self.num_agents, 1),
                dtype=np.float32,
            )
            eval_masks[eval_dones_env] = np.zeros(
                ((eval_dones_env).sum(), self.num_agents, 1), dtype=np.float32
            )

            # 记录当前轮【首次】完成的 thread（忽略等待期间的重复done）
            for eval_i in range(n_threads):
                if eval_dones_env[eval_i] and not round_done_flags[eval_i]:
                    round_done_flags[eval_i] = True

            # 检查当前轮是否所有 thread 都完成
            if all(round_done_flags):
                # 当前轮结束，批量调用 logger callback
                for eval_i in range(n_threads):
                    episode_counts[eval_i] += 1
                    self.logger.eval_thread_done(
                        eval_i
                    )  # logger callback when an episode is done

                # 检查是否达到目标 episode 数
                if all(count >= eval_episodes_per_thread for count in episode_counts):
                    break

                # 重置当前轮标志，进入下一轮
                round_done_flags = [False] * n_threads

        # 计算总 episode 数
        total_episodes = sum(episode_counts)
        self.logger.eval_log(total_episodes)  # logger callback at the end of evaluation

    def set_render_collector(self, collector):
        """
        设置 render 数据收集器

        :param collector: BaseRenderDataCollector 实例或 None
        """
        self._render_collector = collector

    @torch.no_grad()
    def render(self, render_mode="human"):
        """
        渲染模型

        根据 env_num 自动选择串行或并行模式：
        - env_num == 1: 串行模式（原有逻辑）
        - env_num > 1: 并行模式（多环境同时运行）
        """
        self.logger.info("start rendering")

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
        rewards_arr = []
        if self.manual_expand_dims:
            # this env needs manual expansion of the num_of_parallel_envs dimension
            for episode_idx in range(self.algo_args["render"]["render_episodes"]):
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                # Episode 开始 hook
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                if self._render_collector:
                    self._render_collector.on_episode_start(self.envs, episode_idx)

                episode_rgb_array = []
                eval_obs, _, eval_available_actions = self.envs.reset()
                eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                eval_available_actions = (
                    np.expand_dims(np.array(eval_available_actions), axis=0)
                    if eval_available_actions is not None
                    else None
                )
                eval_rnn_states = np.zeros(
                    (
                        self.env_num,
                        self.num_agents,
                        self.recurrent_n,
                        self.rnn_hidden_size,
                    ),
                    dtype=np.float32,
                )
                eval_masks = np.ones(
                    (self.env_num, self.num_agents, 1), dtype=np.float32
                )
                rewards = 0  # 把此处的reward也返回出去
                steps = 0
                step_idx = 0
                while True:
                    steps += 1
                    step_idx += 1
                    eval_actions_collector = []
                    for agent_id in range(self.num_agents):
                        eval_actions, temp_rnn_state = self.actor[agent_id].act(
                            eval_obs[:, agent_id],
                            eval_rnn_states[:, agent_id],
                            eval_masks[:, agent_id],
                            eval_available_actions[:, agent_id]
                            if eval_available_actions is not None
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
                    ) = self.envs.step(eval_actions[0])
                    rewards += eval_rewards[0][0]
                    eval_obs = np.expand_dims(np.array(eval_obs), axis=0)
                    eval_available_actions = (
                        np.expand_dims(np.array(eval_available_actions), axis=0)
                        if eval_available_actions is not None
                        else None
                    )
                    if self.manual_render:
                        if render_mode == "rgb_array":
                            episode_rgb_array.append(self.envs.render())
                        else:
                            self.envs.render()

                    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                    # Step hook（移除硬编码的 episode_obses 收集）
                    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                    if self._render_collector:
                        try:
                            from mmarl.framework.core.render import RenderStepContext
                        except ImportError:
                            # 如果导入失败，跳过 collector hook（向后兼容）
                            pass
                        else:
                            ctx = RenderStepContext(
                                env=self.envs,
                                observations=eval_obs,
                                rewards=eval_rewards,
                                dones=eval_dones,
                                infos=None,  # manual_expand_dims 分支中 infos 未返回
                                actions=eval_actions[0],
                                episode_idx=episode_idx,
                                step_idx=step_idx,
                            )
                            self._render_collector.on_step(ctx)

                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0]:
                        self.logger.info(
                            "total reward of this episode: %s, %s", rewards, steps
                        )
                        if steps < 500:
                            self.logger.warning(
                                "Episode %d terminate early: %d", episode_idx, steps
                            )
                        break

                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                # Episode 结束 hook
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                if self._render_collector:
                    self._render_collector.on_episode_end(self.envs, episode_idx)

                render_rgb_array.append(episode_rgb_array)
                rewards_arr.append(rewards)
        else:
            # this env does not need manual expansion of the num_of_parallel_envs dimension
            # such as dexhands, which instantiates a parallel env of 64 pair of hands
            for episode_idx in range(self.algo_args["render"]["render_episodes"]):
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                # Episode 开始 hook
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                if self._render_collector:
                    self._render_collector.on_episode_start(self.envs, episode_idx)

                episode_rgb_array = []
                eval_obs, _, eval_available_actions = self.envs.reset()
                eval_rnn_states = np.zeros(
                    (
                        self.env_num,
                        self.num_agents,
                        self.recurrent_n,
                        self.rnn_hidden_size,
                    ),
                    dtype=np.float32,
                )
                eval_masks = np.ones(
                    (self.env_num, self.num_agents, 1), dtype=np.float32
                )
                rewards = 0
                steps = 0
                step_idx = 0
                while True:
                    steps += 1
                    step_idx += 1
                    eval_actions_collector = []
                    for agent_id in range(self.num_agents):
                        eval_actions, temp_rnn_state = self.actor[agent_id].act(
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
                    ) = self.envs.step(eval_actions)
                    rewards += eval_rewards[0][0][0]
                    if self.manual_render:
                        if render_mode == "rgb_array":
                            episode_rgb_array.append(self.envs.render())
                        else:
                            self.envs.render()

                    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                    # Step hook
                    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                    if self._render_collector:
                        try:
                            from mmarl.framework.core.render import RenderStepContext
                        except ImportError:
                            # 如果导入失败，跳过 collector hook（向后兼容）
                            pass
                        else:
                            ctx = RenderStepContext(
                                env=self.envs,
                                observations=eval_obs,
                                rewards=eval_rewards,
                                dones=eval_dones,
                                infos=None,  # 此分支中 infos 未返回
                                actions=eval_actions,
                                episode_idx=episode_idx,
                                step_idx=step_idx,
                            )
                            self._render_collector.on_step(ctx)

                    if self.manual_delay:
                        time.sleep(0.1)
                    if eval_dones[0][0]:
                        self.logger.info(
                            "total reward of this episode: %s, %s", rewards, steps
                        )
                        break

                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                # Episode 结束 hook
                # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                if self._render_collector:
                    self._render_collector.on_episode_end(self.envs, episode_idx)

                render_rgb_array.append(episode_rgb_array)
                rewards_arr.append(rewards)
        if "smac" in self.args["env"]:  # replay for smac, no rendering
            if "v2" in self.args["env"]:
                self.envs.env.save_replay()
            else:
                self.envs.save_replay()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 返回：移除硬编码的 episode_obses_arr, lidar_obs_arr
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if render_mode == "rgb_array":
            # 从 collector 获取额外数据
            extra_data = {}
            if self._render_collector:
                extra_data = self._render_collector.get_results()
            return render_rgb_array, rewards_arr, extra_data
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

        self.logger.info(
            "Parallel render: %d episodes, %d envs, %d batches",
            total_episodes,
            self.env_num,
            n_batches,
        )

        all_rgb_arrays = []
        all_rewards = []
        episode_counter = 0

        for batch_idx in range(n_batches):
            # 计算本批次实际需要的 episode 数量
            remaining = total_episodes - episode_counter
            batch_size = min(self.env_num, remaining)

            batch_frames, batch_rewards = self._render_batch(
                render_mode, batch_idx, episode_counter
            )

            # 只取需要的数量
            all_rgb_arrays.extend(batch_frames[:batch_size])
            all_rewards.extend(batch_rewards[:batch_size])
            episode_counter += batch_size

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 返回结果
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if render_mode == "rgb_array":
            extra_data = {}
            if self._render_collector:
                extra_data = self._render_collector.get_results()
            return all_rgb_arrays, all_rewards, extra_data
        else:
            return None

    @torch.no_grad()
    def _render_batch(self, render_mode, batch_idx, episode_offset):
        """
        运行一批并行 episode，等待所有环境完成

        :param render_mode: 渲染模式 ("rgb_array" 或 "human")
        :param batch_idx: 批次索引
        :param episode_offset: episode 索引偏移量
        :return: (frames_list, rewards_list)
        """
        # 重置所有环境
        eval_obs, _, eval_available_actions = self.envs.reset()

        # 初始化 RNN 状态和 masks
        eval_rnn_states = np.zeros(
            (self.env_num, self.num_agents, self.recurrent_n, self.rnn_hidden_size),
            dtype=np.float32,
        )
        eval_masks = np.ones((self.env_num, self.num_agents, 1), dtype=np.float32)

        # 每个环境独立追踪
        episode_frames = [[] for _ in range(self.env_num)]
        episode_rewards = [0.0 for _ in range(self.env_num)]
        done_flags = [False] * self.env_num
        step_counts = [0] * self.env_num

        # Episode 开始 hook（并行模式为每个环境调用）
        if self._render_collector:
            for env_idx in range(self.env_num):
                episode_idx = episode_offset + env_idx
                self._render_collector.on_episode_start(self.envs, episode_idx)

        while not all(done_flags):
            # 获取所有 agent 的动作
            eval_actions_collector = []
            for agent_id in range(self.num_agents):
                eval_actions, temp_rnn_state = self.actor[agent_id].act(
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
                    episode_idx = episode_offset + env_idx
                    self.logger.info(
                        "Episode %d done: reward=%.2f, steps=%d",
                        episode_idx,
                        episode_rewards[env_idx],
                        step_counts[env_idx],
                    )

                    # Episode 结束 hook
                    if self._render_collector:
                        self._render_collector.on_episode_end(self.envs, episode_idx)

            # 重置已完成环境的 RNN 状态
            for env_idx in range(self.env_num):
                if done_flags[env_idx]:
                    eval_rnn_states[env_idx] = np.zeros(
                        (self.num_agents, self.recurrent_n, self.rnn_hidden_size),
                        dtype=np.float32,
                    )
                    eval_masks[env_idx] = np.zeros(
                        (self.num_agents, 1), dtype=np.float32
                    )

        return episode_frames, episode_rewards

    def prep_rollout(self):
        """Prepare for rollout."""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].prep_rollout()
        self.critic.prep_rollout()

    def prep_training(self):
        """Prepare for training."""
        for agent_id in range(self.num_agents):
            self.actor[agent_id].prep_training()
        self.critic.prep_training()

    def save(self):
        """Save model parameters."""
        for agent_id in range(self.num_agents):
            policy_actor = self.actor[agent_id].actor
            torch.save(
                policy_actor.state_dict(),
                str(self.save_dir) + "/actor_agent" + str(agent_id) + ".pt",
            )
        policy_critic = self.critic.critic
        torch.save(
            policy_critic.state_dict(), str(self.save_dir) + "/critic_agent" + ".pt"
        )
        if self.value_normalizer is not None:
            torch.save(
                self.value_normalizer.state_dict(),
                str(self.save_dir) + "/value_normalizer" + ".pt",
            )

    def restore(self):
        """Restore model parameters."""
        for agent_id in range(self.num_agents):
            policy_actor_state_dict = torch.load(
                str(self.algo_args["train"]["model_dir"])
                + "/actor_agent"
                + str(agent_id)
                + ".pt"
            )
            self.actor[agent_id].actor.load_state_dict(policy_actor_state_dict)
        if not self.algo_args["render"]["use_render"]:
            policy_critic_state_dict = torch.load(
                str(self.algo_args["train"]["model_dir"]) + "/critic_agent" + ".pt"
            )
            self.critic.critic.load_state_dict(policy_critic_state_dict)
            if self.value_normalizer is not None:
                value_normalizer_state_dict = torch.load(
                    str(self.algo_args["train"]["model_dir"])
                    + "/value_normalizer"
                    + ".pt"
                )
                self.value_normalizer.load_state_dict(value_normalizer_state_dict)

    def close(self):
        """Close environment, writter, and logger."""
        if self.algo_args["render"]["use_render"]:
            self.envs.close()
        else:
            self.envs.close()
            if (
                self.algo_args["eval"]["use_eval"]
                and self.eval_envs is not self.envs
                and self.eval_envs is not None
            ):
                self.eval_envs.close()
            self.writter.export_scalars_to_json(str(self.log_dir + "/summary.json"))
            self.writter.close()
            self.logger.close()
