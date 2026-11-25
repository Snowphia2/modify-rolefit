from harl.envs.sumo.pettingzoo_sumo_logger import PettingZooSumoLogger
from typing_extensions import override
from typing import Literal


def get_default_test_data(n_eval_rollout_threads: int):
    return {
        "system_total_waiting_time": [],
        "tw_bigger_than_1000": [],
        "llm_token_usage": [],
        "llm_time_usage": [],
        "max_system_total_waiting_time": [
            -1e9 + 7 for _ in range(n_eval_rollout_threads)
        ],
        "system_total_waiting_time_new": [],
    }


class PettingZooSumoLLMLogger(PettingZooSumoLogger):
    def __init__(self, args, algo_args, env_args, num_agents, writter, run_dir):
        super(PettingZooSumoLLMLogger, self).__init__(
            args, algo_args, env_args, num_agents, writter, run_dir
        )
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )

    def init(self, episodes):
        """Initialize the logger."""
        return super().init(episodes)

    @override
    def get_task_name(self) -> Literal["sumo_llm"]:  # type: ignore
        return "sumo_llm"

    def eval_init(self):
        super().eval_init()
        self.test_data = get_default_test_data(
            self.algo_args["eval"]["n_eval_rollout_threads"]
        )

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

    def eval_log(self, eval_episode):
        return super().eval_log(eval_episode)
