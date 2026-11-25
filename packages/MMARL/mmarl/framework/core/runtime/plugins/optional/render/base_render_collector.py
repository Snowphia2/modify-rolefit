"""
Render 数据收集器抽象基类

设计原则：
- BaseRenderDataCollector: 定义 render 数据收集的协议
- RenderStepContext: 传递 step 上下文数据（类型安全）
- Collector 直接访问 env（类似 Metric 访问 transition.env.root_env）
- Runner 只负责调用 hook，不关心收集什么数据
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class RenderStepContext:
    """
    Render step 上下文数据

    用于在 render 循环中传递每步的状态信息。
    """

    env: Any  # VecEnv 或单环境
    observations: Any  # 观测数据
    rewards: Any  # 奖励数据
    dones: Any  # 完成标志
    infos: Any  # 信息字典
    actions: Any  # 动作数据
    episode_idx: int  # 当前 episode 索引
    step_idx: int  # 当前 step 索引


class BaseRenderDataCollector(ABC):
    """
    Render 数据收集器基类

    提供 render 过程中的 hook 机制，允许环境特定的数据收集逻辑。

    使用方式：
        class MyCollector(BaseRenderDataCollector):
            def on_step(self, ctx: RenderStepContext) -> None:
                # 收集数据
                pass

            def get_results(self) -> dict[str, Any]:
                return {"my_data": [...]}
    """

    def on_episode_start(self, env: Any, episode_idx: int) -> None:
        """
        Episode 开始时调用

        子类可覆写此方法，在 episode 开始时进行初始化。

        :param env: 环境对象（VecEnv 或单环境）
        :param episode_idx: 当前 episode 索引
        """
        pass

    @abstractmethod
    def on_step(self, ctx: RenderStepContext) -> None:
        """
        每个 step 后调用，子类必须实现

        这是数据收集的核心方法，每步都会调用。

        :param ctx: Render step 上下文数据
        """
        pass

    def on_episode_end(self, env: Any, episode_idx: int) -> None:
        """
        Episode 结束时调用

        子类可覆写此方法，在 episode 结束时进行数据整理。

        :param env: 环境对象（VecEnv 或单环境）
        :param episode_idx: 当前 episode 索引
        """
        pass

    @abstractmethod
    def get_results(self) -> dict[str, Any]:
        """
        返回收集的数据

        子类必须实现此方法，返回收集到的所有数据。
        返回的字典键名可自定义，会被 merge 到 render_result 中。

        :return: 包含收集数据的字典
        """
        pass


