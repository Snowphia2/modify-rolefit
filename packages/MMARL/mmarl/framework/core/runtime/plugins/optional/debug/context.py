"""
Debug 上下文数据类

提供调试过程中每一步和每个 episode 的上下文信息。
"""

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class DebugStepContext:
    """
    调试步骤上下文 - 封装每一步的原始数据
    
    包含：
    - 环境对象（VecEnv）
    - 步骤和 episode 索引
    - 观测、奖励、动作、完成标志
    - 附加信息（infos）
    """

    env: Any  # VecEnv 环境
    step_idx: int  # 当前步骤索引
    episode_idx: int  # 当前 episode 索引
    observations: np.ndarray  # 观测数据 [n_agents, obs_dim]
    rewards: np.ndarray  # 奖励数据
    dones: np.ndarray  # 完成标志
    actions: np.ndarray  # 执行的动作
    infos: list[dict] | None  # 附加信息


@dataclass
class DebugEpisodeContext:
    """
    Episode 级别上下文
    
    包含：
    - 环境对象
    - Episode 索引
    - Episode 统计信息（总奖励、总步数）
    """

    env: Any  # VecEnv 环境
    episode_idx: int  # 当前 episode 索引
    total_reward: float = 0.0  # Episode 总奖励
    total_steps: int = 0  # Episode 总步数
