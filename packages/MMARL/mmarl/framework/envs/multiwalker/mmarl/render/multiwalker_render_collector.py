"""
MultiWalker Render 数据收集器

收集 MultiWalker 环境在 render 过程中的观测数据和激光雷达数据。

设计原则：
- 直接访问 ctx.env 获取环境信息（类似 Metric 访问 transition.env.root_env）
- 使用临时变量存储当前 episode 数据
- get_results() 返回的键名与旧版兼容
"""

from typing import Any

from mmarl.framework.core.runtime.plugins.optional.render import BaseRenderDataCollector, RenderStepContext


class MultiWalkerRenderCollector(BaseRenderDataCollector):
    """
    MultiWalker 环境的 Render 数据收集器

    收集每个 episode 的观测数据和激光雷达数据。
    """

    def __init__(self):
        """初始化收集器"""
        # 存储所有 episode 的数据
        self.episode_obses_arr = []
        self.lidar_obs_arr = []

        # 当前 episode 的临时存储
        self._current_episode_obses = []
        self._current_lidar_obs = []

    def on_episode_start(self, env: Any, episode_idx: int) -> None:
        """
        Episode 开始：重置临时存储

        :param env: 环境对象（VecEnv）
        :param episode_idx: 当前 episode 索引
        """
        # 获取 agent 数量
        num_agents = getattr(env, "num_agents", 3)
        self._current_episode_obses = [[] for _ in range(num_agents)]
        self._current_lidar_obs = [[] for _ in range(num_agents)]

    def on_step(self, ctx: RenderStepContext) -> None:
        """
        每步收集观测数据

        :param ctx: Render step 上下文数据
        """
        # 获取 agent 数量
        num_agents = getattr(ctx.env, "num_agents", 3)

        # 收集 episode_obses（每个 agent 的观测）
        # 注意：observations 的形状可能是 (1, num_agents, obs_dim) 或 (num_agents, obs_dim)
        observations = ctx.observations
        if observations.ndim == 3:
            # (1, num_agents, obs_dim) -> 取第一个 batch
            observations = observations[0]

        for agent_id in range(num_agents):
            if agent_id < observations.shape[0]:
                self._current_episode_obses[agent_id].append(
                    observations[agent_id].copy()
                )

        # 可选：收集 lidar 数据（如果环境支持）
        # 注意：当前代码中 lidar 数据收集被注释掉了，这里也保持注释状态
        # if hasattr(ctx.env, "get_thru_lidar_obs"):
        #     lidar_obs = ctx.env.get_thru_lidar_obs()
        #     for agent_id in range(num_agents):
        #         self._current_lidar_obs[agent_id].append(lidar_obs)

    def on_episode_end(self, env: Any, episode_idx: int) -> None:
        """
        Episode 结束：保存当前 episode 的数据

        :param env: 环境对象（VecEnv）
        :param episode_idx: 当前 episode 索引
        """
        self.episode_obses_arr.append(self._current_episode_obses)
        self.lidar_obs_arr.append(self._current_lidar_obs)

    def get_results(self) -> dict[str, Any]:
        """
        返回收集的数据

        :return: 包含收集数据的字典
            - episode_obses_arr: 所有 episode 的观测数据
            - lidar_obs_arr: 所有 episode 的激光雷达数据
        """
        return {
            "episode_obses_arr": self.episode_obses_arr,
            "lidar_obs_arr": self.lidar_obs_arr,
        }
