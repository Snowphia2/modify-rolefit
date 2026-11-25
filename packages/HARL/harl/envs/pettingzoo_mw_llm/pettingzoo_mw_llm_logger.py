from harl.common.base_logger import BaseLogger
import numpy as np


def get_default_test_data(n_eval_rollout_threads):
    return {
        "terminate_at": [],
        "angle_data": [[] for _ in range(n_eval_rollout_threads)],
        "package_x": [],
        "delta_angle": [],
        "v_deviation": [],
        "llm_token_usage": [],
        "llm_time_usage": [],
        "angle_data_new": [],
        "delta_angle_new": [],
        "max_angle_data": [-1e9 + 7 for _ in range(n_eval_rollout_threads)],
        "max_delta_angle": [-1e9 + 7 for _ in range(n_eval_rollout_threads)],
    }


class PettingZooMWLLMLogger(BaseLogger):
    def __init__(self, args, algo_args, env_args, num_agents, writter, run_dir):
        super(PettingZooMWLLMLogger, self).__init__(
            args, algo_args, env_args, num_agents, writter, run_dir
        )
        self.episode = 1
        self.is_testing = False
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )
        self.episode_done = [False] * self.algo_args["eval"]["n_eval_rollout_threads"]

    def init(self, episodes):
        """Initialize the logger."""
        super().init(episodes)
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )
        self.episode_done = [False] * self.algo_args["eval"]["n_eval_rollout_threads"]

    def get_task_name(self):
        return "mw_pettingzoo"

    def eval_init(self):
        super().eval_init()
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )
        self.episode_done = [False] * self.algo_args["eval"]["n_eval_rollout_threads"]

    def eval_per_step(self, eval_data):
        """Log evaluation information per step."""
        if not self.test_data:
            super().eval_per_step(eval_data)
        else:
            (
                eval_obs,
                eval_share_obs,
                eval_rewards,
                eval_dones,
                eval_infos,
                eval_available_actions,
            ) = eval_data
            for i in range(len(eval_infos)):
                if not eval_dones[i][0]:
                    self.test_data["angle_data"][i].append(
                        eval_infos[i][0]["package_angle"]
                    )
                    self.test_data["max_angle_data"][i] = max(
                        self.test_data["max_angle_data"][i],
                        eval_infos[i][0]["package_angle"],
                    )
                    if len(self.test_data["angle_data"][i]) > 1:
                        d_a = abs(
                            self.test_data["angle_data"][i][-1]
                            - self.test_data["angle_data"][i][-2]
                        )
                        self.test_data["delta_angle"].append(d_a)
                        self.test_data["max_delta_angle"][i] = max(
                            self.test_data["max_delta_angle"][i],
                            d_a,
                        )
            for i in range(len(eval_infos)):
                if eval_dones[i][0]:
                    self.test_data["terminate_at"].append(eval_infos[i][0]["curr_step"])
                    self.test_data["package_x"].append(eval_infos[i][0]["package_x"])
                    self.test_data["v_deviation"].append(
                        eval_infos[i][0]["v_deviation"]
                    )
                    if eval_infos[i][0]["curr_step"] >= 999:
                        self.test_data["angle_data_new"].append(
                            self.test_data["max_angle_data"][i]
                        )
                        self.test_data["delta_angle_new"].append(
                            self.test_data["max_delta_angle"][i]
                        )
                self.test_data["llm_token_usage"].append(
                    eval_infos[i][0]["llm_token_usage"]
                )
                self.test_data["llm_time_usage"].append(
                    eval_infos[i][0]["llm_time_usage"]
                )
            for eval_i in range(self.algo_args["eval"]["n_eval_rollout_threads"]):
                self.one_episode_rewards[eval_i].append(eval_rewards[eval_i])
            self.eval_infos = eval_infos

    def eval_log(self, eval_episode):
        """Log evaluation information."""
        self.eval_episode_rewards = np.concatenate(
            [rewards for rewards in self.eval_episode_rewards if rewards]
        )
        eval_env_infos = {
            "eval_average_episode_rewards": self.eval_episode_rewards,
            "eval_max_episode_rewards": [np.max(self.eval_episode_rewards)],
            "eval_average_steps": [np.mean(self.test_data["terminate_at"])],
            "eval_terminate_x": [np.mean(self.test_data["package_x"])],
            # "eval_v_deviation": self.test_data["v_deviation"],
            "eval_average_v_deviation": [np.mean(self.test_data["v_deviation"])],
        }
        # print(eval_env_infos)
        self.log_env(eval_env_infos)
        eval_avg_rew = np.mean(self.eval_episode_rewards)
        print("Evaluation average episode reward is {}.\n".format(eval_avg_rew))
        # print(self.eval_episode_rewards)
        self.log_file.write(
            ",".join(map(str, [self.total_num_steps, eval_avg_rew])) + "\n"
        )
        self.log_file.flush()
