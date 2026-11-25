"""Tools for loading and updating configs."""

import time
import os
import json
import yaml


def get_defaults_yaml_args(algo, env):
    """Load config file for user-specified algo and env.
    Args:
        algo: (str) Algorithm name.
        env: (str) Environment name.
    Returns:
        algo_args: (dict) Algorithm config.
        env_args: (dict) Environment config.
    """
    base_path = os.path.split(os.path.dirname(os.path.abspath(__file__)))[0]
    algo_cfg_path = os.path.join(base_path, "configs", "algos_cfgs", f"{algo}.yaml")
    env_cfg_path = os.path.join(base_path, "configs", "envs_cfgs", f"{env}.yaml")

    with open(algo_cfg_path, "r", encoding="utf-8") as file:
        algo_args = yaml.load(file, Loader=yaml.FullLoader)
    with open(env_cfg_path, "r", encoding="utf-8") as file:
        env_args = yaml.load(file, Loader=yaml.FullLoader)
    return algo_args, env_args


def update_args(unparsed_dict, *args):
    """Update loaded config with unparsed command-line arguments.
    Args:
        unparsed_dict: (dict) Unparsed command-line arguments.
        *args: (list[dict]) argument dicts to be updated.
    """

    def update_dict(dict1, dict2):
        for k in dict2:
            if type(dict2[k]) is dict:
                update_dict(dict1, dict2[k])
            else:
                if k in dict1:
                    dict2[k] = dict1[k]

    for args_dict in args:
        update_dict(unparsed_dict, args_dict)


def get_task_name(env, env_args):
    """Get task name."""
    if env == "smac":
        task = env_args["map_name"]
    elif env == "smacv2":
        task = env_args["map_name"]
    elif env == "mamujoco":
        task = f"{env_args['scenario']}-{env_args['agent_conf']}"
    elif env == "pettingzoo_mpe":
        if env_args["continuous_actions"]:
            task = f"{env_args['scenario']}-continuous"
        else:
            task = f"{env_args['scenario']}-discrete"
    elif env == "pettingzoo_mw":
        task = "multiwalker"
    elif env == "sumo":
        task = "sumo"
    elif env == "sumo_llm":
        task = "sumo_llm"
    elif env == "mapdn":
        task = "mapdn"
    elif env == "mapdn_llm":
        task = "mapdn_llm"
    elif env == "gym":
        task = env_args["scenario"]
    elif env == "football":
        task = env_args["env_name"]
    elif env == "dexhands":
        task = env_args["task"]
    elif env == "lag":
        task = f"{env_args['scenario']}-{env_args['task']}"
    elif env == "pettingzoo_mw_llm":
        task = "multiwalker_llm"
    else:
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 兜底：未知环境直接使用环境名
        # 防御性编程：避免 UnboundLocalError
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        task = env

    print(env)
    return task


def init_dir(env, env_args, algo, exp_name, seed, logger_path, logger_args=None):
    """
    初始化结果目录

    新逻辑：
    - 如果 logger_args 中有 run_group，使用新的目录结构
    - 否则回退到旧的目录结构（向后兼容）

    :param env: 环境名称
    :param env_args: 环境参数
    :param algo: 算法名称
    :param exp_name: 实验名称
    :param seed: 随机种子
    :param logger_path: 日志路径（旧逻辑使用）
    :param logger_args: 日志参数（可选，包含 run_group、experiment_dir、job_type）
    :return: (results_path, log_path, models_path, writter)
    """
    if logger_args and "run_group" in logger_args:
        # ✨ 新逻辑：使用 run_group 结构
        from pathlib import Path

        experiment_dir = Path(logger_args["experiment_dir"])
        run_group = logger_args["run_group"]
        job_type = logger_args.get("job_type", "train")

        # ✨ 修改：添加 result 子目录
        # {experiment_dir}/{run_group}/{job_type}/result/
        results_path = experiment_dir / run_group / job_type / "result"
        log_path = results_path / "logs"
        models_path = results_path / "models"
        import os

        os.makedirs(str(log_path), exist_ok=True)
        os.makedirs(str(models_path), exist_ok=True)

        from tensorboardX import SummaryWriter

        writter = SummaryWriter(str(log_path))

        return str(results_path), str(log_path), str(models_path), writter
    else:
        import os

        # 旧逻辑（向后兼容）
        task = get_task_name(env, env_args)
        hms_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        ms_time = str(int(time.time() * 1000) % 1000).zfill(3)
        hms_time_with_ms = f"{hms_time}-{ms_time}"
        results_path = os.path.join(
            logger_path,
            env,
            task,
            algo,
            exp_name,
            "-".join(["seed-{:0>5}".format(seed), hms_time_with_ms]),
        )
        log_path = os.path.join(results_path, "logs")
        os.makedirs(log_path, exist_ok=True)
        from tensorboardX import SummaryWriter

        writter = SummaryWriter(log_path)
        models_path = os.path.join(results_path, "models")
        os.makedirs(models_path, exist_ok=True)
        return results_path, log_path, models_path, writter


def is_json_serializable(value):
    """Check if v is JSON serializable."""
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError, OverflowError):
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # TypeError:     对象不可序列化（dataclass、自定义类等）
        # ValueError:    循环引用、无效值
        # OverflowError: 数值超出 JSON 表示范围
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        return False


def convert_json(obj):
    """Convert obj to a version which can be serialized with JSON."""
    if is_json_serializable(obj):
        return obj
    else:
        # 处理 dataclass（优先于 __dict__ 检查）
        if hasattr(obj, "__dataclass_fields__"):
            from dataclasses import asdict

            try:
                obj_dict = asdict(obj)
                return convert_json(obj_dict)
            except Exception:
                # 如果 asdict 失败，回退到字符串表示
                return str(obj)

        if isinstance(obj, dict):
            return {convert_json(k): convert_json(v) for k, v in obj.items()}

        elif isinstance(obj, tuple):
            return (convert_json(x) for x in obj)

        elif isinstance(obj, list):
            return [convert_json(x) for x in obj]

        elif hasattr(obj, "__name__") and ("lambda" not in obj.__name__):
            return convert_json(obj.__name__)

        elif hasattr(obj, "__dict__") and obj.__dict__:
            obj_dict = {
                convert_json(k): convert_json(v) for k, v in obj.__dict__.items()
            }
            return {str(obj): obj_dict}

        return str(obj)


def save_config(args, algo_args, env_args, run_dir):
    """Save the configuration of the program."""
    # 创建 env_args 的副本，移除运行时字段（这些字段不需要保存到配置文件）
    env_args_copy = env_args.copy()
    # 移除 MMARL 运行时字段（这些字段包含不可序列化的对象）
    env_args_copy.pop("_use_mmarl_env", None)
    env_args_copy.pop("_mmarl_env_id", None)
    env_args_copy.pop("_mmarl_env_cfg", None)
    env_args_copy.pop("_mmarl_playbook_specs", None)
    env_args_copy.pop("_mmarl_metric_cfgs", None)

    config = {"main_args": args, "algo_args": algo_args, "env_args": env_args_copy}
    config_json = convert_json(config)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # default=str：转不了的对象直接用 str() 表示
    # 配置序列化只是留个记录，不是核心功能，何必较真
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    output = json.dumps(
        config_json, separators=(",", ":\t"), indent=4, sort_keys=True, default=str
    )
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as out:
        out.write(output)
