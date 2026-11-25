"""
BaseDebugHandler：调试处理器基类

提供：
1. 生命周期钩子（on_episode_start/on_step/on_episode_end）
2. 数据提取辅助方法（从 obs/state/info/root_env 提取）
3. 控制接口（should_stop）
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from mmarl.framework.core.runtime.plugins.optional.debug.context import DebugStepContext, DebugEpisodeContext


class BaseDebugHandler(ABC):
    """
    调试处理器基类
    
    提供：
    1. 生命周期钩子（on_episode_start/on_step/on_episode_end）
    2. 数据提取辅助方法（从 obs/state/info/root_env 提取）
    3. 控制接口（should_stop）
    
    使用方式：
    ```python
    class MyDebugHandler(BaseDebugHandler):
        def on_step(self, ctx: DebugStepContext) -> None:
            # 使用基类提供的方法提取数据
            obs = self.get_obs(ctx, agent_idx=0)
            root_env = self.get_root_env(ctx)
            # ... 自定义逻辑
    ```
    """

    def __init__(self):
        """初始化调试处理器"""
        self._should_stop = False
        self._episode_data: list[dict] = []

    # ════════════════════════════════════════════════════════════════
    # 生命周期钩子（子类可覆写）
    # ════════════════════════════════════════════════════════════════

    def on_episode_start(self, ctx: DebugEpisodeContext) -> None:
        """
        Episode 开始时调用
        
        :param ctx: Episode 上下文
        """
        pass

    @abstractmethod
    def on_step(self, ctx: DebugStepContext) -> None:
        """
        每步调用（子类必须实现）
        
        :param ctx: 步骤上下文
        """
        pass

    def on_episode_end(self, ctx: DebugEpisodeContext) -> None:
        """
        Episode 结束时调用
        
        :param ctx: Episode 上下文
        """
        pass

    def should_stop(self) -> bool:
        """
        返回 True 停止运行
        
        :return: 是否应该停止
        """
        return self._should_stop

    def stop(self) -> None:
        """设置停止标志"""
        self._should_stop = True

    # ════════════════════════════════════════════════════════════════
    # 数据提取：从 Observation 提取
    # ════════════════════════════════════════════════════════════════

    def get_obs(self, ctx: DebugStepContext, agent_idx: int = 0) -> np.ndarray:
        """
        获取指定 agent 的完整观测
        
        :param ctx: 步骤上下文
        :param agent_idx: Agent 索引（默认 0）
        :return: 观测数组
        """
        return ctx.observations[agent_idx]

    def get_obs_slice(
        self, ctx: DebugStepContext, start: int, end: int, agent_idx: int = 0
    ) -> np.ndarray:
        """
        获取观测的指定切片
        
        :param ctx: 步骤上下文
        :param start: 起始索引
        :param end: 结束索引
        :param agent_idx: Agent 索引（默认 0）
        :return: 观测切片
        """
        return ctx.observations[agent_idx, start:end]

    # ════════════════════════════════════════════════════════════════
    # 数据提取：从 Info 提取
    # ════════════════════════════════════════════════════════════════

    def get_info(self, ctx: DebugStepContext, key: str, agent_idx: int = 0) -> Any:
        """
        从 info 中获取指定键的值
        
        :param ctx: 步骤上下文
        :param key: Info 键名
        :param agent_idx: Agent 索引（默认 0）
        :return: Info 值，如果不存在返回 None
        """
        if ctx.infos is None:
            return None
        return ctx.infos[agent_idx].get(key)

    def get_all_infos(self, ctx: DebugStepContext) -> list[dict]:
        """
        获取所有 agent 的 info
        
        :param ctx: 步骤上下文
        :return: Info 列表
        """
        return ctx.infos or []

    # ════════════════════════════════════════════════════════════════
    # 数据提取：从 Root Env 提取（直接访问模拟器状态）
    # ════════════════════════════════════════════════════════════════

    def get_root_env(self, ctx: DebugStepContext) -> Any:
        """
        获取底层模拟器环境
        
        处理 VecEnv 包装，自动提取 root_env。
        
        :param ctx: 步骤上下文
        :return: 底层模拟器环境
        """
        env = ctx.env
        # 处理 VecEnv 包装
        if hasattr(env, "envs"):
            env = env.envs[0]
        # 处理 MMARL 包装（MMARLEnvInterfaceWithPluginsBase）
        if hasattr(env, "root_env"):
            return env.root_env
        return env

    # ════════════════════════════════════════════════════════════════
    # 数据提取：从 State 提取（全局状态）
    # ════════════════════════════════════════════════════════════════

    def get_state(self, ctx: DebugStepContext) -> np.ndarray | None:
        """
        获取全局状态（如果环境支持）
        
        :param ctx: 步骤上下文
        :return: 全局状态数组，如果不支持返回 None
        """
        env = ctx.env
        if hasattr(env, "state"):
            return env.state()
        return None

    # ════════════════════════════════════════════════════════════════
    # 综合数据端口
    # ════════════════════════════════════════════════════════════════

    def get_step_summary(self, ctx: DebugStepContext) -> dict[str, Any]:
        """
        获取当前步骤的摘要数据
        
        :param ctx: 步骤上下文
        :return: 摘要字典
        """
        return {
            "step_idx": ctx.step_idx,
            "episode_idx": ctx.episode_idx,
            "rewards": ctx.rewards.tolist(),
            "dones": ctx.dones.tolist(),
            "actions": ctx.actions.tolist(),
        }
