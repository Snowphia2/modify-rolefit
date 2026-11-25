"""
PettingZoo Overcooked 环境包装器

将 OvercookedEnv 包装为 PettingZoo ParallelEnv API，供 MMARL 框架使用。
"""

import copy
from typing import Any, Optional
import numpy as np
import gymnasium as gym
from pettingzoo.utils.conversions import parallel_wrapper_fn

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.planning.planners import NO_COUNTERS_PARAMS

from .overcooked_env_config import OvercookedEnvConfig


def _create_overcooked_env(config: OvercookedEnvConfig) -> OvercookedEnv:
    """
    从配置创建 OvercookedEnv 实例

    :param config: Overcooked 环境配置
    :return: OvercookedEnv 实例
    """
    # 创建 MDP
    mdp_params = {
        "layout_name": config.layout_name,
    }

    # 添加奖励塑形参数（如果提供）
    if config.rew_shaping_params:
        mdp_params["rew_shaping_params"] = config.rew_shaping_params

    # 添加可选的 MDP 参数
    if config.start_bonus_orders:
        mdp_params["start_bonus_orders"] = config.start_bonus_orders
    if config.start_all_orders:
        mdp_params["start_all_orders"] = config.start_all_orders
    if config.num_items_for_soup != 3:
        mdp_params["num_items_for_soup"] = config.num_items_for_soup
    if config.order_bonus != 2:
        mdp_params["order_bonus"] = config.order_bonus
    if config.old_dynamics:
        mdp_params["old_dynamics"] = config.old_dynamics

    mdp = OvercookedGridworld.from_layout_name(**mdp_params)

    # 创建环境
    env = OvercookedEnv.from_mdp(
        mdp,
        horizon=config.horizon,
        mlam_params=NO_COUNTERS_PARAMS,
        info_level=0,
    )

    return env


def _env_fn(**kwargs):
    """
    PettingZoo 环境工厂函数

    :param kwargs: 环境参数字典
    :return: PettingZooOvercookedEnv 实例
    """
    config = OvercookedEnvConfig(**kwargs)
    env = PettingZooOvercookedEnv(config)
    return env


parallel_env = parallel_wrapper_fn(_env_fn)


class PettingZooOvercookedEnv:
    """
    PettingZoo Overcooked 环境包装器

    将 OvercookedEnv 包装为 PettingZoo ParallelEnv API。
    支持多智能体并行环境接口。
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "overcooked_v0",
    }

    def __init__(self, config: OvercookedEnvConfig):
        """
        初始化 PettingZoo Overcooked 环境

        :param config: Overcooked 环境配置
        """
        self.config = copy.deepcopy(config)

        # ════════════════════════════════════════════════════════════════
        # 【关键】创建底层 OvercookedEnv（供 Metric 直接访问）
        # ════════════════════════════════════════════════════════════════
        self.root_env = _create_overcooked_env(config)

        # ════════════════════════════════════════════════════════════════
        # 【关键】设置智能体列表（Overcooked 固定为 2 个智能体）
        # ════════════════════════════════════════════════════════════════
        self.agents = [f"player_{i}" for i in range(self.root_env.mdp.num_players)]
        self.possible_agents = self.agents[:]
        self.n_agents = len(self.agents)

        # ════════════════════════════════════════════════════════════════
        # 【关键】设置观测空间和动作空间
        # ════════════════════════════════════════════════════════════════
        # 动作空间：离散，6 个动作（上下左右、interact、stay）
        self.action_space = {
            agent: gym.spaces.Discrete(len(Action.ALL_ACTIONS)) for agent in self.agents
        }

        # 观测空间：使用 featurize_state_mdp 获取特征向量
        dummy_state = self.root_env.mdp.get_standard_start_state()
        obs_p0, obs_p1 = self.root_env.featurize_state_mdp(dummy_state)
        obs_shape = obs_p0.shape

        self.observation_space = {
            agent: gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=obs_shape,
                dtype=np.float32,
            )
            for agent in self.agents
        }

        # 共享观测空间：使用全局状态（可选，这里使用拼接的观测）
        global_obs_shape = (obs_shape[0] * self.n_agents,)
        self.share_observation_space = {
            agent: gym.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=global_obs_shape,
                dtype=np.float32,
            )
            for agent in self.agents
        }

        # ════════════════════════════════════════════════════════════════
        # 【关键】初始化其他属性
        # ════════════════════════════════════════════════════════════════
        self._seed = 0
        self.cur_step = 0
        self.max_cycles = config.horizon

        # ════════════════════════════════════════════════════════════════
        # 【关键】奖励塑形参数
        # ════════════════════════════════════════════════════════════════
        self._initial_reward_shaping_factor = config.reward_shaping_factor
        self.reward_shaping_factor = config.reward_shaping_factor
        self.reward_shaping_horizon = config.reward_shaping_horizon
        self._total_steps = 0  # 全局步数计数（用于退火）

        # ════════════════════════════════════════════════════════════════
        # 【关键】初始化事件系统（空列表，消除特殊情况）
        # ════════════════════════════════════════════════════════════════
        self.events: list = []
        self.event_managers: list = []

        # 初始化环境（reset 一次以设置初始状态）
        self.reset()

    def reset(
        self, seed: Optional[int] = None
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        """
        重置环境并返回初始观测

        :param seed: 随机种子（可选）
        :return: (observations, infos) 元组
        """
        if seed is not None:
            self._seed = seed

        # 重置底层环境
        self.root_env.reset(regen_mdp=True)
        self.cur_step = 0

        # 获取初始观测
        state = self.root_env.state
        obs_p0, obs_p1 = self.root_env.featurize_state_mdp(state)

        # 转换为字典格式
        observations = {
            self.agents[0]: obs_p0.astype(np.float32),
            self.agents[1]: obs_p1.astype(np.float32),
        }

        # 创建 infos 字典
        infos = {
            agent: {
                "cur_step": self.cur_step,
            }
            for agent in self.agents
        }

        return observations, infos

    def _update_reward_shaping_factor(self) -> None:
        """
        线性退火 reward_shaping_factor

        根据 reward_shaping_horizon 线性减少 factor，让后期训练逐渐依赖 sparse reward。
        """
        self._total_steps += 1
        if self.reward_shaping_horizon > 0:
            fraction = max(1 - self._total_steps / self.reward_shaping_horizon, 0)
            self.reward_shaping_factor = fraction * self._initial_reward_shaping_factor

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, np.ndarray],  # observations
        dict[str, float],  # rewards
        dict[str, bool],  # terminations
        dict[str, bool],  # truncations
        dict[str, dict[str, Any]],  # infos
    ]:
        """
        执行一步环境步进

        :param actions: 智能体动作字典，格式为 {agent_id: action_index}
        :return: (observations, rewards, terminations, truncations, infos) 元组
        """
        # ════════════════════════════════════════════════════════════════
        # 【关键】将字典格式的动作转换为 joint_action
        # ════════════════════════════════════════════════════════════════
        # actions: {"player_0": 0, "player_1": 3}
        # 转换为: (Action.INDEX_TO_ACTION[0], Action.INDEX_TO_ACTION[3])
        joint_action = tuple(
            Action.INDEX_TO_ACTION[actions[agent]] for agent in self.agents
        )

        # ════════════════════════════════════════════════════════════════
        # 【关键】更新步数（在调用 step 之前，与其他环境保持一致）
        # ════════════════════════════════════════════════════════════════
        self.cur_step += 1

        # ════════════════════════════════════════════════════════════════
        # 【关键】调用底层环境的 step 方法
        # ════════════════════════════════════════════════════════════════
        next_state, sparse_reward, done, env_info = self.root_env.step(joint_action)

        # ════════════════════════════════════════════════════════════════
        # 【关键】获取观测
        # ════════════════════════════════════════════════════════════════
        obs_p0, obs_p1 = self.root_env.featurize_state_mdp(next_state)
        observations = {
            self.agents[0]: obs_p0.astype(np.float32),
            self.agents[1]: obs_p1.astype(np.float32),
        }

        # ════════════════════════════════════════════════════════════════
        # 【关键】处理奖励（组合 sparse reward 和 shaped reward）
        # ════════════════════════════════════════════════════════════════
        # OvercookedEnv.step() 返回的是 sparse reward（只在汤送达时才有）
        # shaped reward 在 env_info["shaped_r_by_agent"] 中
        shaped_rewards = env_info.get("shaped_r_by_agent", [0, 0])

        # 组合奖励：sparse + factor * shaped
        rewards = {
            self.agents[i]: float(sparse_reward)
            + self.reward_shaping_factor * float(shaped_rewards[i])
            for i in range(len(self.agents))
        }

        # 更新退火（可选）
        self._update_reward_shaping_factor()

        # ════════════════════════════════════════════════════════════════
        # 【关键】处理终止和截断
        # ════════════════════════════════════════════════════════════════
        # 检查是否达到最大步数
        truncations = {
            agent: (self.cur_step >= self.max_cycles) for agent in self.agents
        }
        terminations = {agent: done for agent in self.agents}

        # ════════════════════════════════════════════════════════════════
        # 【关键】构建 infos 字典
        # ════════════════════════════════════════════════════════════════
        infos = {}
        for i, agent in enumerate(self.agents):
            infos[agent] = {
                "cur_step": self.cur_step,
                "bad_transition": truncations[agent],
            }
            # 添加 Overcooked 特定的信息
            if "agent_infos" in env_info and i < len(env_info["agent_infos"]):
                infos[agent].update(env_info["agent_infos"][i])
            if "sparse_r_by_agent" in env_info:
                infos[agent]["sparse_reward"] = env_info["sparse_r_by_agent"][i]
            if "shaped_r_by_agent" in env_info:
                infos[agent]["shaped_reward"] = env_info["shaped_r_by_agent"][i]

        # 添加 episode 信息（如果存在）
        # 注意：episode 信息应该添加到每个 agent 的 info 中，而不是顶层
        if "episode" in env_info:
            episode_info = env_info["episode"]
            for agent in self.agents:
                infos[agent]["episode"] = episode_info

        return observations, rewards, terminations, truncations, infos

    def state(self) -> np.ndarray:
        """
        获取全局状态（用于共享观测）

        :return: 全局状态向量
        """
        state = self.root_env.state
        obs_p0, obs_p1 = self.root_env.featurize_state_mdp(state)
        # 拼接所有智能体的观测作为全局状态
        global_state = np.concatenate([obs_p0, obs_p1]).astype(np.float32)
        return global_state

    def close(self) -> None:
        """关闭环境"""
        # OvercookedEnv 没有 close 方法，这里留空
        pass

    def seed(self, seed: int) -> None:
        """
        设置随机种子

        :param seed: 随机种子
        """
        self._seed = seed
        # OvercookedEnv 的随机性主要在 reset 时控制，这里记录 seed

    def render(self) -> Optional[np.ndarray]:
        """
        渲染环境

        :return: RGB 数组（如果支持）或 None
        """
        # OvercookedEnv 有可视化功能，但这里先返回 None
        # 后续可以实现渲染功能
        return None
