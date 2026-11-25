from harl.common.base_logger import BaseLogger
import numpy as np


def get_default_test_data(n_eval_rollout_threads: int):
    return {
        "system_total_waiting_time": [],
        "tw_bigger_than_1000": [],
        "max_system_total_waiting_time": [
            -1e9 + 7 for _ in range(n_eval_rollout_threads)
        ],
        "system_total_waiting_time_new": [],
    }


class PettingZooSumoLogger(BaseLogger):
    def __init__(self, args, algo_args, env_args, num_agents, writter, run_dir):
        super(PettingZooSumoLogger, self).__init__(
            args, algo_args, env_args, num_agents, writter, run_dir
        )
        self.episode = 1
        self.is_testing = False
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )
        self.considered_done = [False] * self.algo_args["eval"][
            "n_eval_rollout_threads"
        ]

    def init(self, episodes):
        """Initialize the logger."""
        super().init(episodes)
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )
        self.considered_done = [False] * self.algo_args["eval"][
            "n_eval_rollout_threads"
        ]

    def get_task_name(self):
        return "sumo"

    def eval_init(self):
        super().eval_init()
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )
        self.considered_done = [False] * self.algo_args["eval"][
            "n_eval_rollout_threads"
        ]

    def _eval_per_step_hook(
        self, 
        eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions,
        active_mask: list[bool] | None = None
    ):
        """SUMO 特定的评估逻辑"""
        for i in range(len(eval_infos)):
            # 跳过非 active 的 thread
            if active_mask is not None and not active_mask[i]:
                continue
            
            if not eval_dones[i][0]:
                self.test_data["system_total_waiting_time"].append(
                    eval_infos[i][0]["system_total_waiting_time"]
                )
                self.test_data["max_system_total_waiting_time"][i] = max(
                    self.test_data["max_system_total_waiting_time"][i],
                    eval_infos[i][0]["system_total_waiting_time"],
                )
                if (
                    eval_infos[i][0]["system_total_waiting_time"] > 2000
                    and not self.considered_done[i]
                ):
                    self.considered_done[i] = True
                    self.test_data["system_total_waiting_time_new"].append(
                        self.test_data["max_system_total_waiting_time"][i]
                    )
                    self.test_data["tw_bigger_than_1000"].append(
                        eval_infos[i][0]["system_total_waiting_time"]
                    )

    def eval_log(self, eval_episode):
        """Log evaluation information."""
        self.eval_episode_rewards = np.concatenate(
            [rewards for rewards in self.eval_episode_rewards if rewards]
        )
        eval_env_infos = {
            "eval_average_episode_rewards": self.eval_episode_rewards,
            "eval_max_episode_rewards": [np.max(self.eval_episode_rewards)],
            "eval_system_total_waiting_time_avg": [
                np.mean(self.test_data["system_total_waiting_time"])
            ],
            "eval_system_total_waiting_time_all": [
                np.sum(self.test_data["system_total_waiting_time"])
            ],
        }
        self.log_env(eval_env_infos)
        eval_avg_rew = np.mean(self.eval_episode_rewards)
        print("Evaluation average episode reward is {}.\n".format(eval_avg_rew))
        # print(self.eval_episode_rewards)
        self.log_file.write(
            ",".join(map(str, [self.total_num_steps, eval_avg_rew])) + "\n"
        )
        self.log_file.flush()
