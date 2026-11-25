from harl.common.base_logger import BaseLogger
import numpy as np


def get_default_test_data(n_eval_rollout_threads: int):
    return {
        "terminate_at": [],
        "angle_data": [[] for _ in range(n_eval_rollout_threads)],
        "delta_angle": [],
        "package_x": [],
        "v_deviation": [],
        "angle_data_new": [],
        "delta_angle_new": [],
        "max_angle_data": [-1e9 + 7 for _ in range(n_eval_rollout_threads)],
        "max_delta_angle": [-1e9 + 7 for _ in range(n_eval_rollout_threads)],
        "terrain_params": [],  # 存储每个 episode 的 terrain 参数
    }


class PettingZooMWLogger(BaseLogger):
    def __init__(self, args, algo_args, env_args, num_agents, writter, run_dir):
        super(PettingZooMWLogger, self).__init__(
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

    def _eval_per_step_hook(
        self,
        eval_obs,
        eval_share_obs,
        eval_rewards,
        eval_dones,
        eval_infos,
        eval_available_actions,
        active_mask: list[bool] | None = None,
    ):
        """MultiWalker 特定的评估逻辑"""
        # 如果没有 test_data，直接返回（基类已处理 rewards 收集）
        if not self.test_data:
            return

        n_threads = len(eval_infos)
        for i in range(n_threads):
            # 跳过非 active 的 thread
            if active_mask is not None and not active_mask[i]:
                continue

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

            if eval_dones[i][0]:
                self.test_data["terminate_at"].append(eval_infos[i][0]["curr_step"])
                self.test_data["package_x"].append(eval_infos[i][0]["package_x"])
                self.test_data["v_deviation"].append(
                    eval_infos[i][0].get("v_deviation", 0)
                )
                if eval_infos[i][0]["curr_step"] >= 999:
                    self.test_data["angle_data_new"].append(
                        self.test_data["max_angle_data"][i]
                    )
                    self.test_data["delta_angle_new"].append(
                        self.test_data["max_delta_angle"][i]
                    )

            if len(self.test_data["terrain_params"]) < len(eval_infos):
                terrain_angle = eval_infos[i][0].get("terrain_angle", None)
                terrain_slope_length = eval_infos[i][0].get(
                    "terrain_slope_length", None
                )
                self.test_data["terrain_params"].append(
                    {
                        "rank": i,
                        "angle": terrain_angle,
                        "slope_length": terrain_slope_length,
                    }
                )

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

        # 【迁移】terrain 打印逻辑已迁移到 Summary 系统
        # 调用 Summary 生成报告（如果已注册）
        ctx = {
            "eval_episode": eval_episode,
            "total_num_steps": self.total_num_steps,
        }

        for summary in self._summaries:
            try:
                report = summary.generate(self, ctx)
                if report:
                    print(report)
            except Exception as e:
                print(f"Warning: Summary '{summary.name}' failed: {e}")

        self.log_file.write(
            ",".join(map(str, [self.total_num_steps, eval_avg_rew])) + "\n"
        )
        self.log_file.flush()
