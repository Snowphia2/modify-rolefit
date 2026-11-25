"""
自定义 Event 示例

演示如何使用 override 机制替换框架默认的 Event 实现。
"""

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from mmarl.framework.core.env.events import BaseEvent, BaseEventParams
from mmarl.framework.core.override import override_candidate
from mmarl.framework.envs.multiwalker.mmarl.events import SpeedChangeEvent

if TYPE_CHECKING:
    from mmarl.framework.core.env import MMARLEnv


@dataclass
class MySpeedChangeEventParams(BaseEventParams):
    """自定义速度变更事件参数"""

    trigger_step: int
    new_target_v: float
    smooth_transition: bool = True  # 是否平滑过渡


@override_candidate(SpeedChangeEvent)
class MySpeedChangeEvent(BaseEvent):
    """
    自定义速度变更事件

    相比框架默认实现，增加了平滑过渡功能。
    """

    def __init__(
        self, trigger_step: int, new_target_v: float, smooth_transition: bool = True
    ):
        """
        初始化自定义速度变更事件

        :param trigger_step: 触发步数
        :param new_target_v: 新的目标速度
        :param smooth_transition: 是否平滑过渡（默认 True）
        """
        self.trigger_step = trigger_step
        self.new_target_v = new_target_v
        self.smooth_transition = smooth_transition
        self._transition_started = False

    def on_reset(self, env: "MMARLEnv", ctx: dict[str, Any]) -> None:
        """重置时重置状态"""
        self._transition_started = False

    def before_step(
        self,
        env: "MMARLEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 前不做任何操作"""
        pass

    def after_step(
        self,
        env: "MMARLEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 后检查是否需要改变速度

        如果启用了平滑过渡，会在触发步数附近逐步调整速度。
        """
        current_step = ctx.get("step", 0)

        # 检查是否是 move scenario
        from harl.envs.pettingzoo_mw.walker.multiwalker.mw_move import (
            MultiWalkerEnv as _env_move,
        )

        if not (hasattr(env, "root_env") and isinstance(env.root_env, _env_move)):
            return

        if current_step == self.trigger_step:
            if self.smooth_transition:
                # 平滑过渡：在接下来的 10 步内逐步调整
                self._transition_started = True
                self._target_v_start = env.root_env.target_v
                self._transition_steps = 10
            else:
                # 立即改变
                env.root_env.target_v = self.new_target_v
        elif self._transition_started:
            # 执行平滑过渡
            elapsed = current_step - self.trigger_step
            if elapsed < self._transition_steps:
                # 线性插值
                alpha = elapsed / self._transition_steps
                env.root_env.target_v = (
                    self._target_v_start * (1 - alpha) + self.new_target_v * alpha
                )
            else:
                # 过渡完成
                env.root_env.target_v = self.new_target_v
                self._transition_started = False


# 注意：如果要添加更多 override 候选，记得在 __init__.py 中启用它们
# 否则会在启动时收到警告
