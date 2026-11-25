"""Base logger."""

import time
import os
import numpy as np
import wandb
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

try:
    from common_logger import get_logger

    logger = get_logger(__name__)
except ImportError:
    # 如果 common_logger 未安装，使用标准 logging
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)


class BaseLogger:
    """Base logger class.
    Used for logging information in the on-policy training pipeline.
    """

    def __init__(self, args, algo_args, env_args, num_agents, writter, run_dir):
        """Initialize the logger."""
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args
        self.task_name = self.get_task_name()
        self.num_agents = num_agents
        self.writter = writter
        self.run_dir = run_dir
        self.log_file = open(
            os.path.join(run_dir, "progress.txt"), "w", encoding="utf-8"
        )

        # ═══════════════════════════════════════════════════════════════
        # 标准 Logger：暴露标准日志接口（info/debug/warning/error）
        # ═══════════════════════════════════════════════════════════════
        # 创建实例级标准 logger，使其支持标准日志方法
        try:
            from common_logger import get_logger

            self._std_logger = get_logger(self.__class__.__name__)
        except ImportError:
            import logging

            self._std_logger = logging.getLogger(self.__class__.__name__)

        # 【新增】从 env_args 中提取 Summary 配置
        self._summaries = []
        if "_mmarl_summary_specs" in env_args:
            from mmarl.framework.core.env.plugins.optional.summaries import SummarySpec

            for spec in env_args["_mmarl_summary_specs"]:
                if isinstance(spec, SummarySpec):
                    self._summaries.append(spec.build())

    def get_task_name(self):
        """Get the task name."""
        raise NotImplementedError

    def init(self, episodes):
        """Initialize the logger."""
        self.start = time.time()
        self.episodes = episodes
        self.train_episode_rewards = np.zeros(
            self.algo_args["train"]["n_rollout_threads"]
        )
        self.done_episodes_rewards = []

    def episode_init(self, episode):
        """Initialize the logger for each episode."""
        self.episode = episode

    def per_step(self, data):
        """Process data per step."""
        (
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
        ) = data
        dones_env = np.all(dones, axis=1)
        reward_env = np.mean(rewards, axis=1).flatten()
        self.train_episode_rewards += reward_env
        for t in range(self.algo_args["train"]["n_rollout_threads"]):
            if dones_env[t]:
                self.done_episodes_rewards.append(self.train_episode_rewards[t])
                self.train_episode_rewards[t] = 0

    def episode_log(
        self, actor_train_infos, critic_train_info, actor_buffer, critic_buffer
    ):
        """Log information for each episode."""
        self.total_num_steps = (
            self.episode
            * self.algo_args["train"]["episode_length"]
            * self.algo_args["train"]["n_rollout_threads"]
        )
        self.end = time.time()
        logger.info(
            "Env %s Task %s Algo %s Exp %s updates %d/%d episodes, total num timesteps %d/%d, FPS %d.",
            self.args["env"],
            self.task_name,
            self.args["algo"],
            self.args["exp_name"],
            self.episode,
            self.episodes,
            self.total_num_steps,
            self.algo_args["train"]["num_env_steps"],
            int(self.total_num_steps / (self.end - self.start)),
        )

        critic_train_info["average_step_rewards"] = critic_buffer.get_mean_rewards()
        self.log_train(actor_train_infos, critic_train_info)

        logger.info(
            "Average step reward is %s.",
            critic_train_info["average_step_rewards"],
        )

        if len(self.done_episodes_rewards) > 0:
            aver_episode_rewards = np.mean(self.done_episodes_rewards)
            logger.info(
                "Some episodes done, average episode reward is %s.\n",
                aver_episode_rewards,
            )
            self.writter.add_scalars(
                "train_episode_rewards",
                {"aver_rewards": aver_episode_rewards},
                self.total_num_steps,
            )
            self.done_episodes_rewards = []

    def eval_init(self):
        """Initialize the logger for evaluation."""
        self.total_num_steps = (
            self.episode
            * self.algo_args["train"]["episode_length"]
            * self.algo_args["train"]["n_rollout_threads"]
        )
        self.eval_episode_rewards = []
        self.one_episode_rewards = []
        for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
            self.one_episode_rewards.append([])
            self.eval_episode_rewards.append([])

    def eval_per_step(self, eval_data, active_mask: list[bool] | None = None):
        """Log evaluation information per step.
        
        模板方法：处理解构、active_mask 过滤、rewards 收集，
        然后调用 _eval_per_step_hook 让子类添加环境特定逻辑。
        
        :param eval_data: 评估数据元组
        :param active_mask: 可选，标记哪些 thread 是 active 的（当前轮未完成）
                            如果为 None，则对所有 thread 收集数据（向后兼容）
        """
        (
            eval_obs,
            eval_share_obs,
            eval_rewards,
            eval_dones,
            eval_infos,
            eval_available_actions,
        ) = eval_data
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 收集 rewards（只对 active thread）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
            if active_mask is None or active_mask[eval_i]:
                self.one_episode_rewards[eval_i].append(eval_rewards[eval_i])
        
        self.eval_infos = eval_infos
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 调用子类钩子方法
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._eval_per_step_hook(
            eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions,
            active_mask=active_mask
        )

    def _eval_per_step_hook(
        self, 
        eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions,
        active_mask: list[bool] | None = None
    ):
        """子类钩子方法，用于添加环境特定的评估逻辑
        
        子类可覆写此方法以添加环境特定的指标收集逻辑。
        注意：rewards 收集已在 eval_per_step 中完成，无需在此重复。
        
        :param active_mask: 标记哪些 thread 是 active 的，子类可据此过滤数据收集
        """
        pass

    def eval_thread_done(self, tid):
        """Log evaluation information."""
        # 对所有维度求和，确保返回标量
        episode_total_reward = np.sum(self.one_episode_rewards[tid])
        self.eval_episode_rewards[tid].append(episode_total_reward)
        self.one_episode_rewards[tid] = []

    def eval_log(self, eval_episode):
        """Log evaluation information."""
        self.eval_episode_rewards = np.concatenate(
            [rewards for rewards in self.eval_episode_rewards if rewards]
        )
        eval_env_infos = {
            "eval_average_episode_rewards": self.eval_episode_rewards,
            "eval_max_episode_rewards": [np.max(self.eval_episode_rewards)],
        }
        self.log_env(eval_env_infos)
        eval_avg_rew = np.mean(self.eval_episode_rewards)

        # ========================================
        # 输出详细的评估结果（使用 Rich）
        # ========================================
        console = Console()

        # 创建 Episode 奖励表格
        episode_table = Table(
            title=f"Episode 奖励明细（共 {len(self.eval_episode_rewards)} 个 episode）",
            show_header=True,
            header_style="bold cyan",
        )
        episode_table.add_column("Episode", justify="center", style="cyan", width=10)
        episode_table.add_column("奖励", justify="right", style="green", width=15)

        # 添加每个 episode 的奖励
        for i, reward in enumerate(self.eval_episode_rewards, 1):
            # 防御性转换：确保 reward 是标量
            reward_scalar = float(reward) if not np.isscalar(reward) else reward
            episode_table.add_row(str(i), f"{reward_scalar:.4f}")

        # 创建统计信息表格
        stats_table = Table(
            show_header=True, header_style="bold magenta", title="统计信息", box=None
        )
        stats_table.add_column("指标", style="magenta", width=12)
        stats_table.add_column("数值", justify="right", style="yellow", width=15)

        stats_table.add_row("平均奖励", f"{eval_avg_rew:.4f}")
        stats_table.add_row(
            "最大奖励", f"{float(np.max(self.eval_episode_rewards)):.4f}"
        )
        stats_table.add_row(
            "最小奖励", f"{float(np.min(self.eval_episode_rewards)):.4f}"
        )
        stats_table.add_row("标准差", f"{float(np.std(self.eval_episode_rewards)):.4f}")

        # 使用 Panel 包装整体输出
        console.print()  # 空行
        console.print(
            Panel(
                episode_table,
                title="[bold green]评估完成[/bold green]",
                border_style="green",
                padding=(1, 2),
            )
        )
        console.print(stats_table)
        console.print()  # 空行

        # 【新增】调用所有注册的 Summary
        ctx = {
            "eval_episode": eval_episode,
            "total_num_steps": self.total_num_steps,
        }

        for summary in self._summaries:
            try:
                report = summary.generate(self, ctx)
                if report:
                    # 保留 print 用于格式化输出（用户需要看到的表格）
                    print(report)
            except Exception as e:
                logger.warning("Summary '%s' failed: %s", summary.name, e)

        self.log_file.write(
            ",".join(map(str, [self.total_num_steps, eval_avg_rew])) + "\n"
        )
        self.log_file.flush()

    def log_train(self, actor_train_infos, critic_train_info):
        """Log training information."""
        # log actor
        for agent_id in range(self.num_agents):
            for k, v in actor_train_infos[agent_id].items():
                agent_k = "agent%i/" % agent_id + k
                self.writter.add_scalars(agent_k, {agent_k: v}, self.total_num_steps)
        # log critic
        for k, v in critic_train_info.items():
            critic_k = "critic/" + k
            self.writter.add_scalars(critic_k, {critic_k: v}, self.total_num_steps)

    def log_env(self, env_infos):
        """Log environment information."""
        for k, v in env_infos.items():
            if len(v) > 0:
                self.writter.add_scalars(k, {k: np.mean(v)}, self.total_num_steps)
        # 仅当 wandb.init() 已被调用时才记录（避免 wandb 关闭时崩溃）
        if wandb.run is not None:
            wandb.log(
                {
                    "eval_average_episode_rewards": np.mean(
                        env_infos["eval_average_episode_rewards"]
                    ),
                }
            )

    # ═══════════════════════════════════════════════════════════════
    # 标准 Logger 接口：代理模式，暴露标准日志方法
    # ═══════════════════════════════════════════════════════════════
    # 设计理念：让 BaseLogger 兼容标准 logger 接口，消除特殊情况
    # 用户可以直接调用 self.logger.info() 而不需要关心底层实现

    def debug(self, msg, *args, **kwargs):
        """记录 DEBUG 级别日志"""
        self._std_logger.debug(msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        """记录 INFO 级别日志"""
        self._std_logger.info(msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        """记录 WARNING 级别日志"""
        self._std_logger.warning(msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        """记录 ERROR 级别日志"""
        self._std_logger.error(msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs):
        """记录 CRITICAL 级别日志"""
        self._std_logger.critical(msg, *args, **kwargs)

    def close(self):
        """Close the logger."""
        self.log_file.close()
