from harl.runners.off_policy_base_runner import OffPolicyBaseRunner
import rich.pretty
import time
import wandb
import hydra
import rich
from harl.runners import RUNNER_REGISTRY
from datetime import datetime
from .types.task.eval_type import EvalConfig
from .train import _to_dict
from .train import _to_harl_dict as _train_to_harl_dict
import os
from harl.runners.on_policy_ma_runner import OnPolicyMARunner
import json
import atexit
from harl.envs.pettingzoo_mw.pettingzoo_mw_logger import PettingZooMWLogger
from moviepy.video.io.VideoFileClip import VideoFileClip
import imageio
from typing import cast
from enum import Enum
import math

os.environ["SDL_VIDEODRIVER"] = "dummy"


class Env(Enum):
    MAPDN = "mapdn"
    MAPDN_LLM = "mapdn_llm"
    SUMO = "sumo"
    PETTINGZOO_MW = "pettingzoo_mw"
    PETTINGZOO_MW_LLM = "pettingzoo_mw_llm"
    SUMO_LLM = "sumo_llm"


def _to_harl_dict(
    cfg: EvalConfig,
):
    (
        algo_dict,
        env_dict,
        basic_info,
        algorithm_name,
        env_name,
        scenario_name,
        run_group,
        save_group,
    ) = _train_to_harl_dict(cfg)

    rich.print(algo_dict)

    if (
        hasattr(cfg.eval_scenario, "env_tweak")
        and cfg.eval_scenario.env_tweak is not None
    ):
        eval_env_tweak = _to_dict(cfg.eval_scenario.env_tweak)
        for key in eval_env_tweak.keys():
            if not key.startswith("_") and key != "tweak_types":
                env_dict[key] = eval_env_tweak[key]
                print(f"eval_env_tweak: {key} = {eval_env_tweak[key]}")

    if hasattr(cfg.eval_scenario, "events") and cfg.eval_scenario.events is not None:
        env_dict["events"] = _to_dict(cfg.eval_scenario)["events"]

    return (
        algo_dict,
        env_dict,
        basic_info,
        algorithm_name,
        env_name,
        scenario_name,
        run_group,
        save_group,
    )


def export_gif(config_name, frames_arr, rewards_arr):
    # 文件夹

    rich.print(f"Exporting gif for {config_name}")
    gif_dir = os.path.join(
        hydra.core.hydra_config.HydraConfig.get().runtime.output_dir,  # type: ignore
        "./videos/",
    )
    gif_folder = os.path.join(gif_dir, f"{config_name}")
    os.makedirs(gif_folder, exist_ok=True)

    # rich.print(frames_arr)
    for i, frames in enumerate(frames_arr):
        # 1. gif生成
        rewards = rewards_arr[i]
        gif_path = os.path.join(
            gif_folder,
            f"{config_name}_[{rewards:.2f}]_{i}.gif",
        )
        imageio.mimwrite(
            gif_path,
            frames,
            duration=10,
        )

        # 3. 视频生成
        clip = VideoFileClip(gif_path)
        clip.write_videofile(
            os.path.join(
                gif_folder,
                f"{config_name}_[{rewards:.2f}]_{i}.mp4",
            ),
            codec="libx264",
            logger=None,
        )

        # 删除前面的gif
        os.remove(gif_path)


def frequency_distribution_dicts(data, key_name, start_at=None, end_at=None, step=None):
    """
    计算数据的频率分布（支持小数步长）。
    Args:
        data: 数据列表
        key_name: 键名
        start_at: 起始值
        end_at: 结束值
        step: 步长（可为小数）
    Returns:
        dict: 频率分布字典
    """
    if start_at is None:
        start_at = math.floor(min(data))
    if end_at is None:
        end_at = math.ceil(max(data))
    if step is None:
        step = (end_at - start_at) / 10
    if step == 0:
        step = 1
    # 支持小数步长
    bins = []
    current = start_at
    while current < end_at:
        bins.append((current, min(current + step, end_at)))
        current += step
    frequency_distribution = {}
    for left, right in bins:
        # 保留小数点后两位
        left_str = f"{left:.2f}".rstrip("0").rstrip(".")
        right_str = f"{right:.2f}".rstrip("0").rstrip(".")
        frequency_distribution[f"{key_name}_[{left_str}-{right_str}]"] = sum(
            1 for x in data if left <= x < right
        )
    return frequency_distribution


def frequency_larger_than_dicts(data, key_name, start_at=None, end_at=None, step=None):
    """
    计算大于等于某阈值的频率分布（支持小数步长）。
    Args:
        data: 数据列表
        key_name: 键名
        start_at: 起始值
        end_at: 结束值
        step: 步长（可为小数）
    Returns:
        dict: 频率分布字典
    """
    if start_at is None:
        start_at = math.floor(min(data))
    if end_at is None:
        end_at = math.ceil(max(data))
    if step is None:
        step = (end_at - start_at) / 10
    if step == 0:
        step = 1
    # 支持小数步长
    thresholds = []
    current = start_at
    while current < end_at:
        thresholds.append(current)
        current += step
    frequency_distribution = {}
    for threshold in thresholds:
        threshold_str = f"{threshold:.2f}".rstrip("0").rstrip(".")
        frequency_distribution[f"{key_name} > {threshold_str}"] = sum(
            1 for x in data if x >= threshold
        )
    return frequency_distribution


def statistics_dicts(
    data,
    key_name,
    choices=["cnt", "avg", "sum", "freq_distribute", "freq_larger_than"],
    freq_distribute_args={},
    freq_larger_than_args={},
):
    statistics_dict = {}
    for choice in choices:
        if choice == "cnt":
            statistics_dict[f"{key_name}_cnt"] = len(data)
        elif choice == "avg":
            if len(data) > 0:
                statistics_dict[f"{key_name}_avg"] = sum(data) / len(data)
            else:
                statistics_dict[f"{key_name}_avg"] = "N/A"
        elif choice == "sum":
            statistics_dict[f"{key_name}_sum"] = sum(data)
        elif choice == "freq_distribute":
            statistics_dict[f"{key_name}_freq_distribute"] = (
                frequency_distribution_dicts(data, key_name, **freq_distribute_args)
            )
        elif choice == "freq_larger_than":
            statistics_dict[f"{key_name}_freq_larger_than"] = (
                frequency_larger_than_dicts(data, key_name, **freq_larger_than_args)
            )
    return statistics_dict


def eval(
    config: EvalConfig,
):
    rich.print(f"Evaluation started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 0. 处理参数
    (
        algo_dict,
        env_dict,
        basic_info,
        algorithm_name,
        env_name,
        scenario_name,
        run_group,
        save_group,
    ) = _to_harl_dict(config)

    this_env = Env(env_name)
    this_env_is_mw_series = (
        this_env == Env.PETTINGZOO_MW or this_env == Env.PETTINGZOO_MW_LLM
    )

    # 1. 加载模型
    env_folder = ""
    if this_env == Env.PETTINGZOO_MW:
        env_folder = "multiwalker"
    elif this_env == Env.PETTINGZOO_MW_LLM:
        env_folder = "multiwalker"
    elif this_env == Env.SUMO:
        env_folder = "sumo"
    elif this_env == Env.SUMO_LLM:
        env_folder = "sumo"
    elif this_env == Env.MAPDN:
        env_folder = "mapdn"
    elif this_env == Env.MAPDN_LLM:
        env_folder = "mapdn"
    model_path = f"./results/models/{save_group}/{env_name}/{env_folder}/{algorithm_name}/[{algorithm_name}]<{scenario_name}>"
    rich.print(f"Loading model from {model_path}")

    # 2. 通用的env_tweak方法
    name_suffix = ""
    rich.print(config.environment.env_tweak.tweak_types)
    tweak_types = config.environment.env_tweak.tweak_types
    if this_env_is_mw_series:
        tweak_types = ["n_walkers", *sorted(config.environment.env_tweak.tweak_types)]
    env_tweaks = _to_dict(config.environment.env_tweak)
    for key in tweak_types:
        if not key.startswith("_"):
            name_suffix += f"<{key}={env_tweaks.get(key, None)}>"
    model_path += name_suffix

    seed_folder = next(
        folder for folder in os.listdir(model_path) if folder.startswith("seed-")
    )

    checkpoint_path = os.path.join(model_path, seed_folder, "models")
    rich.print(f"Loading model from {checkpoint_path}")

    # 2. 修改参数为eval可用的
    def _modify_algo_and_env_dict():
        algo_dict["train"]["model_dir"] = checkpoint_path  # 模型位置

        # eval thread
        algo_dict["eval"]["n_eval_rollout_threads"] = (
            config.eval_settings.general.eval_threads
        )
        algo_dict["eval"]["eval_episodes"] = config.eval_settings.general.eval_episodes

        # render
        algo_dict["render"]["use_render"] = config.eval_settings.functions.render
        algo_dict["render"]["render_episodes"] = (
            config.eval_settings.functions.render_episodes
        )

        # logger
        algo_dict["logger"]["log_dir"] = f"./results/logs/{save_group}"

        # disturbances的引入
        if this_env_is_mw_series:
            env_dict["custom"]["is_eval"] = True
            env_dict["custom"]["eval_disturb"] = _to_dict(config.eval_scenario).get(
                "disturbances", []
            )

    _modify_algo_and_env_dict()

    rich.pretty.pprint(
        {"basic_info": basic_info, "algo_dict": algo_dict, "env_dict": env_dict},
        expand_all=True,
    )

    # 3. 初始化runner
    runner = RUNNER_REGISTRY[algorithm_name](basic_info, algo_dict, env_dict)

    @atexit.register
    def _cleanup():
        runner.close()
        # wandb.finish()

    is_online_policy = hasattr(runner, "logger")
    start_time = time.time()
    # 4. render？还是eval？
    if config.eval_settings.functions.render:

        def _render():
            render_mode = "rgb_array"
            episode_obses_arr = None
            lidar_obs_arr = None

            is_online_policy = hasattr(runner, "logger")
            print(f"is_online_policy: {is_online_policy}")
            is_online_policy = True
            if is_online_policy and this_env_is_mw_series:
                (
                    rgb_array,
                    rewards_arr,
                    episode_obses_arr,
                    lidar_obs_arr,
                ) = runner.render(render_mode)
            else:
                (
                    rgb_array,
                    rewards_arr,
                ) = runner.render(render_mode)
            config_name = f"[{algorithm_name}]<{env_name}>_{scenario_name}{name_suffix}"
            if rgb_array is not None:
                export_gif(
                    config_name=config_name,
                    frames_arr=rgb_array,
                    rewards_arr=rewards_arr,
                )
            if not is_online_policy:
                return
            # 保存episode_obses_arr到JSON文件
            if this_env_is_mw_series:
                if (
                    episode_obses_arr is not None
                    and config.eval_settings.functions.export_angle_data
                ):
                    json_dir = os.path.join(
                        hydra.core.hydra_config.HydraConfig.get().runtime.output_dir,  # type: ignore
                        "./data/",
                    )
                    os.makedirs(json_dir, exist_ok=True)

                    json_path = os.path.join(
                        json_dir, f"{config_name}_episode_obses.json"
                    )

                    # # 将numpy数组转换为列表以便JSON序列化
                    episode_obses_serializable = []
                    for episode in episode_obses_arr:
                        episode_serializable = []
                        for agent_obses in episode:
                            episode_serializable.append(
                                [obs.tolist() for obs in agent_obses]
                            )
                        episode_obses_serializable.append(episode_serializable)

                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(episode_obses_serializable, f, ensure_ascii=False)

                    # 和上面一样，也存一份lidar_obs_arr
                    json_path = os.path.join(json_dir, f"{config_name}_lidar_obs.json")
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(lidar_obs_arr, f, ensure_ascii=False)

                    rich.print(f"Episode observations saved to: {json_path}")

        _render()
        if hasattr(runner, "eval_envs") and runner.eval_envs is not None:
            runner.eval_envs.close()
        runner.close()
        end_time = time.time()
        print(f"Render time: {end_time - start_time} seconds")
    else:
        # 根据是否是off-policy，选择不同的eval方式
        angle_arr = []
        logger: PettingZooMWLogger
        if is_online_policy:
            runner = cast(OnPolicyMARunner, runner)
            logger = runner.logger
            assert logger is not None
            logger.is_testing = (
                True  # 标识目前在eval；但是eval这个词被它用了，只能用test了。
            )
            runner.eval()
            assert runner.eval_envs is not None
            runner.eval_envs.reset()
            terminate_arr = logger.test_data.get("terminate_at", [])
        else:
            runner = cast(OffPolicyBaseRunner, runner)
            runner.eval(1)
            terminate_arr = runner.eval_episode_lens
            logger = None  # type: ignore

        # 开始计算
        # 2.1 计算提前摔倒的次数
        terminate_cnt = 0
        package_x = []
        early_terminate_arr = []
        for i in range(len(terminate_arr)):
            if (
                terminate_arr[i] + 2 < config.environment.env_tweak.max_cycles
            ):  # +2 去除一点边际问题
                terminate_cnt += 1
                early_terminate_arr.append(terminate_arr[i])
            if this_env_is_mw_series and is_online_policy:
                package_x.append(
                    logger.test_data["package_x"][i]
                    if is_online_policy
                    else runner.episode_xs[i]  # type: ignore
                )
        # 关闭eval_envs和runner
        if hasattr(runner, "eval_envs") and runner.eval_envs is not None:
            runner.eval_envs.close()
        runner.close()

        end_time = time.time()

        assert config.environment.env_tweak.max_cycles is not None

        print(f"[THIS ENV] {this_env}")

        return_result = {
            "desc": f"[{algorithm_name}]<{scenario_name}>_{config.eval_scenario.name}_{_to_dict(config.eval_scenario).get('desc', 'original')}",
            "algo": algorithm_name,
            "variant": scenario_name,
            "scenario": config.eval_scenario.name,
            "total_time": end_time - start_time,
        }

        if this_env_is_mw_series:
            angle_arr = []
            package_x = []
            delta_angle = []
            angle_data_new = []
            delta_angle_new = []
            if is_online_policy:
                angle_arr = logger.test_data.get("angle_data", [])
                package_x = logger.test_data.get("package_x", [])
                delta_angle = logger.test_data.get("delta_angle", [])
                angle_data_new = logger.test_data.get("angle_data_new", [])
                delta_angle_new = logger.test_data.get("delta_angle_new", [])
            else:
                runner = cast(OffPolicyBaseRunner, runner)
                angle_arr = runner.mw_angles
                package_x = runner.mw_package_x
                delta_angle = runner.mw_delta_angles
                angle_data_new = runner.mw_angle_data_new
                delta_angle_new = runner.mw_delta_angle_new

            angle_flatten = [item for sublist in angle_arr for item in sublist]

            return_result1 = {
                "terminate_cnt": terminate_cnt,
                "avg_terminate_at": statistics_dicts(
                    early_terminate_arr,
                    "avg_terminate_at",
                    choices=["avg"],
                ),
                "total_episodes": len(terminate_arr),
                "total_time": end_time - start_time,
                "delta_angle_statistics": statistics_dicts(
                    delta_angle_new,
                    "delta_angle",
                    choices=["avg", "sum", "freq_larger_than"],
                    # freq_distribute_args={"start_at": 0, "end_at": 30, "step": 1},
                    freq_larger_than_args={"start_at": 0, "end_at": 5, "step": 0.2},
                ),
                "angle_data_statistics": statistics_dicts(
                    angle_data_new,
                    "angle_data",
                    choices=[
                        "cnt",
                        "avg",
                        "sum",
                        # "freq_distribute",
                        "freq_larger_than",
                    ],
                    # freq_distribute_args={"start_at": 0, "end_at": 30, "step": 2},
                    freq_larger_than_args={"start_at": 0, "end_at": 10, "step": 0.5},
                ),
                "old_angle_data_statistics": statistics_dicts(
                    angle_flatten,
                    "angle_data",
                    choices=[
                        "cnt",
                        "avg",
                        "sum",
                        "freq_distribute",
                        "freq_larger_than",
                    ],
                    freq_distribute_args={"start_at": 0, "end_at": 30, "step": 2},
                    freq_larger_than_args={"start_at": 0, "end_at": 10, "step": 0.5},
                ),
                "package_x_statistics": statistics_dicts(
                    package_x,
                    "package_x",
                    choices=[
                        "cnt",
                        "avg",
                        "sum",
                        "freq_distribute",
                        "freq_larger_than",
                    ],
                ),
                # "angle_data_avg"
                # "angle_data": angle_flatten,
                # "angle_data_grouped": angle_arr,
            }

            return_result.update(return_result1)
        elif this_env == Env.MAPDN or this_env == Env.MAPDN_LLM:
            percentage_of_v_out_of_control = []
            percentage_of_lower_than_lower_v = []
            percentage_of_higher_than_upper_v = []
            totally_controllable_ratio = []
            average_voltage_deviation = []
            average_voltage = []
            max_voltage_drop_deviation = []
            max_voltage_rise_deviation = []
            total_line_loss = []
            q_loss = []
            destroy = []
            sum_rewards = []

            if is_online_policy:
                percentage_of_v_out_of_control = logger.test_data[
                    "percentage_of_v_out_of_control"
                ]
                percentage_of_lower_than_lower_v = logger.test_data[
                    "percentage_of_lower_than_lower_v"
                ]
                percentage_of_higher_than_upper_v = logger.test_data[
                    "percentage_of_higher_than_upper_v"
                ]
                totally_controllable_ratio = logger.test_data[
                    "totally_controllable_ratio"
                ]
                average_voltage_deviation = logger.test_data[
                    "average_voltage_deviation"
                ]
                average_voltage = logger.test_data["average_voltage"]
                max_voltage_drop_deviation = logger.test_data[
                    "max_voltage_drop_deviation"
                ]
                max_voltage_rise_deviation = logger.test_data[
                    "max_voltage_rise_deviation"
                ]
                total_line_loss = logger.test_data["total_line_loss"]
                q_loss = logger.test_data["q_loss"]
                destroy = logger.test_data["destroy"]
                sum_rewards = logger.test_data["sum_rewards"]
            else:
                runner = cast(OffPolicyBaseRunner, runner)
                percentage_of_v_out_of_control = (
                    runner.mapdn_percentage_of_v_out_of_control
                )
                percentage_of_lower_than_lower_v = (
                    runner.mapdn_percentage_of_lower_than_lower_v
                )
                percentage_of_higher_than_upper_v = (
                    runner.mapdn_percentage_of_higher_than_upper_v
                )
                totally_controllable_ratio = runner.mapdn_totally_controllable_ratio
                average_voltage_deviation = runner.mapdn_average_voltage_deviation
                average_voltage = runner.mapdn_average_voltage
                max_voltage_drop_deviation = runner.mapdn_max_voltage_drop_deviation
                max_voltage_rise_deviation = runner.mapdn_max_voltage_rise_deviation
                total_line_loss = runner.mapdn_total_line_loss
                q_loss = runner.mapdn_q_loss
                destroy = runner.mapdn_destroy
                sum_rewards = runner.mapdn_sum_rewards

            return_result1 = {
                "terminate_cnt": terminate_cnt,
                "avg_terminate_at": sum(early_terminate_arr) / len(early_terminate_arr),
                "total_episodes": len(terminate_arr),
                "percentage_of_v_out_of_control_statistics": statistics_dicts(
                    percentage_of_v_out_of_control,
                    "percentage_of_v_out_of_control",
                    choices=["avg", "sum", "freq_larger_than"],
                    freq_larger_than_args={"start_at": 0, "end_at": 1, "step": 0.1},
                ),
                "percentage_of_lower_than_lower_v_statistics": statistics_dicts(
                    percentage_of_lower_than_lower_v,
                    "percentage_of_lower_than_lower_v",
                    choices=["avg", "sum", "freq_larger_than"],
                    freq_larger_than_args={"start_at": 0, "end_at": 1, "step": 0.1},
                ),
                "percentage_of_higher_than_upper_v_statistics": statistics_dicts(
                    percentage_of_higher_than_upper_v,
                    "percentage_of_higher_than_upper_v",
                    choices=["avg", "sum", "freq_larger_than"],
                    freq_larger_than_args={"start_at": 0, "end_at": 1, "step": 0.1},
                ),
                "totally_controllable_ratio_statistics": statistics_dicts(
                    totally_controllable_ratio,
                    "totally_controllable_ratio",
                    choices=["avg", "sum", "freq_larger_than"],
                    freq_larger_than_args={"start_at": 0, "end_at": 1, "step": 0.1},
                ),
                "average_voltage_deviation_statistics": statistics_dicts(
                    average_voltage_deviation,
                    "average_voltage_deviation",
                    choices=["avg", "sum", "freq_larger_than"],
                    freq_larger_than_args={"start_at": 0, "end_at": 1, "step": 0.1},
                ),
                # "avg_percentage_of_v_out_of_control": sum(
                #     percentage_of_v_out_of_control
                # )
                # / len(percentage_of_v_out_of_control),
                # "avg_percentage_of_lower_than_lower_v": sum(
                #     percentage_of_lower_than_lower_v
                # )
                # / len(percentage_of_lower_than_lower_v),
                # "avg_percentage_of_higher_than_upper_v": sum(
                #     percentage_of_higher_than_upper_v
                # )
                # / len(percentage_of_higher_than_upper_v),
                # "avg_totally_controllable_ratio": sum(totally_controllable_ratio)
                # / len(totally_controllable_ratio),
                # "avg_average_voltage_deviation": sum(average_voltage_deviation)
                # / len(average_voltage_deviation),
                # "avg_average_voltage": sum(average_voltage) / len(average_voltage),
                # "avg_max_voltage_drop_deviation": sum(max_voltage_drop_deviation)
                # / len(max_voltage_drop_deviation),
                # "avg_max_voltage_rise_deviation": sum(max_voltage_rise_deviation)
                # / len(max_voltage_rise_deviation),
                # "avg_total_line_loss": sum(total_line_loss) / len(total_line_loss),
                # "avg_q_loss": sum(q_loss) / len(q_loss),
                # "avg_destroy": sum(destroy) / len(destroy),
                # "avg_sum_rewards": sum(sum_rewards) / len(sum_rewards),
            }
            return_result.update(return_result1)
        elif this_env == Env.SUMO or this_env == Env.SUMO_LLM:
            system_total_waiting_time = []
            system_total_waiting_time_new = []
            if is_online_policy:
                system_total_waiting_time = logger.test_data[
                    "system_total_waiting_time"
                ]
                system_total_waiting_time_new = logger.test_data[
                    "system_total_waiting_time_new"
                ]
            else:
                runner = cast(OffPolicyBaseRunner, runner)
                system_total_waiting_time = runner.sumo_system_total_waiting_time
                system_total_waiting_time_new = (
                    runner.sumo_system_total_waiting_time_new
                )

            return_result1 = {
                "system_total_waiting_time": sum(system_total_waiting_time)
                / (len(system_total_waiting_time) + 1),
                "tw_bigger_than_1000_max": max(system_total_waiting_time),
                "wait_statistics": statistics_dicts(
                    system_total_waiting_time,
                    "system_total_waiting_time",
                    choices=[
                        "cnt",
                        "avg",
                        "sum",
                        "freq_larger_than",
                    ],
                    freq_larger_than_args={"start_at": 0, "end_at": 10000, "step": 500},
                ),
                "new_wait_statistics": statistics_dicts(
                    system_total_waiting_time_new,
                    "system_total_waiting_time",
                    choices=[
                        "cnt",
                        "avg",
                        "sum",
                        "freq_larger_than",
                    ],
                    freq_larger_than_args={"start_at": 0, "end_at": 10000, "step": 500},
                ),
            }
            return_result.update(return_result1)
        else:
            return_result = {
                "desc": f"[{algorithm_name}]<{scenario_name}>_{config.eval_scenario.name}_{_to_dict(config.eval_scenario).get('desc', 'original')}",
                "algo": algorithm_name,
                "variant": scenario_name,
                "scenario": config.eval_scenario.name,
                "total_time": end_time - start_time,
            }
        if (
            this_env == Env.SUMO_LLM
            or this_env == Env.MAPDN_LLM
            or this_env == Env.PETTINGZOO_MW_LLM
        ):
            llm_token_usage = []
            llm_time_usage = []
            if is_online_policy:
                llm_token_usage = logger.test_data["llm_token_usage"]
                llm_time_usage = logger.test_data["llm_time_usage"]
            else:
                runner = cast(OffPolicyBaseRunner, runner)
                llm_token_usage = runner.llm_token_usage
                llm_time_usage = runner.llm_time_usage

            llm_token_usage = [x for x in llm_token_usage if x != -1]
            llm_time_usage = [x for x in llm_time_usage if x != -1]
            return_result["llm_trigger_cnt"] = len(llm_token_usage)
            return_result["llm_token_usage"] = statistics_dicts(
                llm_token_usage,
                "llm_token_usage",
                choices=["avg", "sum"],
            )
            return_result["llm_time_usage"] = statistics_dicts(
                llm_time_usage,
                "llm_time_usage",
                choices=["avg", "sum"],
            )
        print(f"Evaluation time: {end_time - start_time} seconds")

        return_result["full_configs"] = _to_dict(config)
        return return_result

    end_time = time.time()
    print(f"Evaluation time: {end_time - start_time} seconds")


@hydra.main(
    config_path="../1.config/task/eval", config_name="default", version_base=None
)
def main(cfg: EvalConfig):
    rich.pretty.pprint(_to_dict(cfg), expand_all=True)

    # 2. 整理参数，转换为dict以传导给harl
    (
        algo_dict,
        env_dict,
        basic_info,
        algorithm_name,
        env_name,
        scenario_name,
        run_group,
        save_group,
    ) = _to_harl_dict(cfg)

    # 3. 初始化wandb
    wandb.init(
        project=cfg.wandb.wandb_project,
        config={"original": _to_dict(cfg), "algo": algo_dict, "env": env_dict},
        sync_tensorboard=True,
        # name=run_name + f"_{ts}",
        group=run_group,
        job_type="eval",
        tags=[
            env_name,
            algorithm_name,
            scenario_name,
        ],
    )
    # 5. 启动训练
    result = eval(cfg)
    # 保存结果到JSON文件
    """
    将评估结果保存为JSON格式文件
    根据当前时间创建目录结构并保存结果
    """
    if result is not None:
        import json
        from datetime import datetime

        # 获取当前时间
        now = datetime.now()
        mmdd = now.strftime("%m%d")
        hhmm = now.strftime("%H%M%S")

        # 创建保存路径
        save_dir = f"./results/runs/{mmdd}/{hhmm}"
        try:
            if cfg.batch_run_group is not None:
                save_dir = f"./results/runs/{mmdd}/{cfg.batch_run_group}"
        except Exception:
            pass

        os.makedirs(save_dir, exist_ok=True)

        # 保存为JSON文件
        """
        处理result中的numpy类型（如np.int32），将其转换为Python原生类型，确保可以被json序列化
        """
        import numpy as np

        def convert_np(obj):
            """
            递归地将dict/list中的numpy类型转换为Python原生类型
            """
            if isinstance(obj, dict):
                return {k: convert_np(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_np(v) for v in obj]
            elif isinstance(obj, np.generic):
                return obj.item()
            else:
                return obj

        result = convert_np(result)
        json_path = os.path.join(
            save_dir, f"{env_name}_{algorithm_name}_{scenario_name}.json"
        )
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"Results saved to: {json_path}")

        wandb.log(result)  # type: ignore


if __name__ == "__main__":
    main()
