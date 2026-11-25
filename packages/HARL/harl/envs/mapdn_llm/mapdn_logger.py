from harl.envs.mapdn.mapdn_logger import MAPDNLogger


def get_default_test_data(episode_count: int):
    return {
        "terminate_at": [],
        "percentage_of_v_out_of_control": [],
        "percentage_of_lower_than_lower_v": [],
        "percentage_of_higher_than_upper_v": [],
        "totally_controllable_ratio": [],
        "average_voltage_deviation": [],
        "average_voltage": [],
        "max_voltage_drop_deviation": [],
        "max_voltage_rise_deviation": [],
        "total_line_loss": [],
        "q_loss": [],
        "destroy": [],
        "sum_rewards": [],
        "llm_token_usage": [],
        "llm_time_usage": [],
    }


class MapdnLLMLogger(MAPDNLogger):
    def __init__(self, args, algo_args, env_args, num_agents, writter, run_dir):
        super(MapdnLLMLogger, self).__init__(
            args, algo_args, env_args, num_agents, writter, run_dir
        )
        self.episode = 1
        self.is_testing = False
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )

    def init(self, episodes):
        """Initialize the logger."""
        super().init(episodes)
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )

    def eval_init(self):
        super().eval_init()
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )

    def get_task_name(self):  # type: ignore
        return "mapdn_llm"

    def eval_per_step(self, eval_data):
        """Log evaluation information per step."""
        super().eval_per_step(eval_data)
        (
            eval_obs,
            eval_share_obs,
            eval_rewards,
            eval_dones,
            eval_infos,
            eval_available_actions,
        ) = eval_data
        for i in range(len(eval_infos)):
            self.test_data["llm_token_usage"].append(
                eval_infos[i][0]["llm_token_usage"]
            )
            self.test_data["llm_time_usage"].append(eval_infos[i][0]["llm_time_usage"])
