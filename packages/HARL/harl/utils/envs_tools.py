"""Tools for HARL."""

import os
import random
import numpy as np
import torch
from harl.utils.env_factories import ENV_FACTORY_REGISTRY


def check(value):
    """Check if value is a numpy array, if so, convert it to a torch tensor."""
    output = torch.from_numpy(value) if isinstance(value, np.ndarray) else value
    return output


def get_shape_from_obs_space(obs_space):
    """Get shape from observation space.
    Args:
        obs_space: (gym.spaces or list) observation space
    Returns:
        obs_shape: (tuple) observation shape
    """
    if obs_space.__class__.__name__ == "Box":
        obs_shape = obs_space.shape
    elif obs_space.__class__.__name__ == "list":
        obs_shape = obs_space
    else:
        raise NotImplementedError
    return obs_shape


def get_shape_from_act_space(act_space):
    """Get shape from action space.
    Args:
        act_space: (gym.spaces) action space
    Returns:
        act_shape: (tuple) action shape
    """
    if act_space.__class__.__name__ == "Discrete":
        act_shape = 1
    elif act_space.__class__.__name__ == "MultiDiscrete":
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == "Box":
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == "MultiBinary":
        act_shape = act_space.shape[0]
    else:
        raise NotImplementedError(
            f"Unsupported action space: {act_space.__class__.__name__}"
        )
    return act_shape


def make_train_env(env_name, seed, n_threads, env_args):
    """
    创建训练环境

    :param env_name: 环境名称
    :param seed: 随机种子
    :param n_threads: 并行环境数量
    :param env_args: 环境参数字典
    :return: VecEnv 实例
    """
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MMARL 优先：直接调用，不涉及任何 MMARL 细节
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    if env_args.get("_use_mmarl_env", False):
        mmarl_env_id = env_args.get("_mmarl_env_id")
        return mmarl_env_id.interface_factory.make_train_env(seed, n_threads, env_args)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # HARL 路径：特殊处理 DexHands
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    if env_name == "dexhands":
        from harl.envs.dexhands.dexhands_env import DexHandsEnv

        return DexHandsEnv({"n_threads": n_threads, **env_args})

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # HARL 路径：从注册表获取工厂
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    factory = ENV_FACTORY_REGISTRY.get(env_name)
    if factory is None:
        print("Can not support the " + env_name + "environment.")
        raise NotImplementedError

    return factory.make_train_env(seed, n_threads, env_args)


def make_eval_env(env_name, seed, n_threads, env_args):
    """
    创建评估环境

    :param env_name: 环境名称
    :param seed: 随机种子
    :param n_threads: 并行环境数量
    :param env_args: 环境参数字典
    :return: VecEnv 实例
    """
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MMARL 优先：直接调用，不涉及任何 MMARL 细节
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    if env_args.get("_use_mmarl_env", False):
        mmarl_env_id = env_args.get("_mmarl_env_id")
        return mmarl_env_id.interface_factory.make_eval_env(seed, n_threads, env_args)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # HARL 路径：特殊处理 DexHands
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    if env_name == "dexhands":  # dexhands does not support running multiple instances
        raise NotImplementedError

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # HARL 路径：从注册表获取工厂
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    factory = ENV_FACTORY_REGISTRY.get(env_name)
    if factory is None:
        print("Can not support the " + env_name + "environment.")
        raise NotImplementedError

    return factory.make_eval_env(seed, n_threads, env_args)


def make_render_env(env_name, seed, env_args, n_threads=1):
    """
    创建渲染环境

    :param env_name: 环境名称
    :param seed: 随机种子
    :param env_args: 环境参数字典
    :param n_threads: 并行环境数量（默认 1，串行模式）
    :return: (env, manual_render, manual_expand_dims, manual_delay, env_num)
    """
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # MMARL 优先：直接调用，不涉及任何 MMARL 细节
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    if env_args.get("_use_mmarl_env", False):
        mmarl_env_id = env_args.get("_mmarl_env_id")
        return mmarl_env_id.interface_factory.make_render_env(seed, env_args, n_threads)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # HARL 路径：从注册表获取工厂
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    factory = ENV_FACTORY_REGISTRY.get(env_name)
    if factory is None:
        print("Can not support the " + env_name + "environment.")
        raise NotImplementedError

    return factory.make_render_env(seed, env_args, n_threads)


def set_seed(args):
    """Seed the program."""
    if not args["seed_specify"]:
        args["seed"] = np.random.randint(1000, 10000)
    random.seed(args["seed"])
    np.random.seed(args["seed"])
    os.environ["PYTHONHASHSEED"] = str(args["seed"])
    torch.manual_seed(args["seed"])
    torch.cuda.manual_seed(args["seed"])
    torch.cuda.manual_seed_all(args["seed"])


def get_num_agents(env, env_args, envs):
    """
    获取环境中的智能体数量

    :param env: 环境名称
    :param env_args: 环境参数字典
    :param envs: 环境实例
    :return: 智能体数量
    """
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # SMAC 特殊处理：需要从 map 配置中获取
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    if env == "smac":
        from harl.envs.smac.smac_maps import get_map_params

        return get_map_params(env_args["map_name"])["n_agents"]

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 其他环境：直接使用 envs.n_agents
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    return envs.n_agents
