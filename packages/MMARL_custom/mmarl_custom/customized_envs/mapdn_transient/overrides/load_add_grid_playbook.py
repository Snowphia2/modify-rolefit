"""
负载增加网格测试 Playbook：Eval/Render 用

特性：
- 11 组参数网格：负载增加值 0.0 ~ 1.0（步长 0.1）
- 单窗口扰动：50~150
- 在 restore_step 时恢复正常状态
- 240 步 episode

设计原则：
- 基于 rank/episode_count 分配参数组合
- 在 trigger_step 时应用扰动，在 restore_step 时恢复
- 使用 LoadAddEvent 作为底层支撑
"""

from typing import Any, TYPE_CHECKING
from dataclasses import dataclass, field

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.mapdn.mmarl.playbooks.base_playbook import (
    MapdnBasePlaybook,
)
from mmarl.framework.envs.mapdn.mmarl.events import LoadAddEvent, LoadAddParams
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.mapdn.mmarl.mmarl_mapdn_env import MMARLMapdnEnv


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class DisturbanceWindow:
    """扰动窗口"""

    trigger_step: int  # 开始扰动
    restore_step: int  # 恢复正常


@dataclass
class LoadAddGridParams(BasePlaybookParams):
    """
    负载增加网格测试 Playbook 参数

    :param num_groups: 参数组数（11 组，覆盖 0.0~1.0）
    :param add_value_min: 最小增加值（0.0 Mvar）
    :param add_value_max: 最大增加值（1.0 Mvar）
    :param windows: 扰动窗口列表（单窗口）
    :param ramp_up_steps: 负载线性爬升步数
    :param hold_steps: 负载维持步数
    :param ramp_down_steps: 负载线性降低步数
    """

    num_groups: int = 11
    add_value_min: float = 0.0
    add_value_max: float = 1.0
    windows: list[DisturbanceWindow] = field(
        default_factory=lambda: [DisturbanceWindow(trigger_step=50, restore_step=150)]
    )
    ramp_up_steps: int = 20
    hold_steps: int = 60
    ramp_down_steps: int = 20


# ════════════════════════════════════════════════════════════════
# 参数网格生成器
# ════════════════════════════════════════════════════════════════


class LoadAddParameterGrid:
    """
    负载增加参数网格：生成 11 组参数

    - 11 个等步长负载增加值（0.0 ~ 1.0，步长 0.1）
    """

    def __init__(self, params: LoadAddGridParams) -> None:
        self.params = params
        self.grid: list[float] = []

        # ════════════════════════════════════════════════════════════════
        # 生成 11 个等步长值
        # ════════════════════════════════════════════════════════════════
        n = params.num_groups
        for i in range(n):
            add_value = params.add_value_min + i * (
                params.add_value_max - params.add_value_min
            ) / (n - 1)
            self.grid.append(add_value)

    def get_by_index(self, idx: int) -> float:
        """根据索引获取参数（循环映射）"""
        return self.grid[idx % len(self.grid)]

    def total(self) -> int:
        """参数组合总数"""
        return len(self.grid)


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class LoadAddGridPlaybook(MapdnBasePlaybook):
    """
    负载增加网格测试 Playbook：Eval/Render 专用

    特性：
    - 11 组参数网格
    - 单窗口扰动（50~150）
    - 在 restore_step 时恢复正常状态

    设计：
    - on_reset: 根据 rank/episode_count 确定当前参数
    - before_step: 在 trigger_step 时应用 LoadAddEvent
    - before_step: 在 restore_step 时应用反向 LoadAddEvent 恢复
    """

    def __init__(self, name: str, params: LoadAddGridParams | None = None) -> None:
        if params is None:
            params = LoadAddGridParams()
        super().__init__(name, params=params)

        self._grid = LoadAddParameterGrid(params)

        # 当前 episode 的参数
        self._target_add_value: float = 0.0  # 目标峰值
        self._current_add_value: float = 0.0  # 当前累计值
        self._trigger_step: int | None = None  # 扰动触发步数
        self._is_disturbed: bool = False

    def get_events(self) -> list["EventSpec"]:
        """扰动在 before_step 中动态应用"""
        return []

    def on_reset(self, env: "MMARLMapdnEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时根据 rank/episode_count 设置参数"""
        rank = ctx.get("env_rank", 0)
        episode_count = ctx.get("episode_count", 1)

        # 计算参数组合索引
        total = self._grid.total()
        if rank == 0:
            combination_idx = (episode_count - 1) % total
        else:
            combination_idx = rank % total

        self._target_add_value = self._grid.get_by_index(combination_idx)
        self._current_add_value = 0.0
        self._trigger_step = None
        self._is_disturbed = False

        # 日志
        logger.info(
            "[LoadAddGrid] Episode %d, Rank %d (组合 %d/%d): LoadAdd=%.3f Mvar",
            episode_count,
            rank,
            combination_idx,
            total - 1,
            self._target_add_value,
        )

    def before_step(
        self,
        env: "MMARLMapdnEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """Step 前处理线性爬升逻辑"""
        current_step = ctx.get("step", 0)
        params = self.params
        assert isinstance(params, LoadAddGridParams)

        root_env = env.root_env
        if root_env is None:
            return

        # ════════════════════════════════════════════════════════════════
        # 检查是否进入扰动窗口
        # ════════════════════════════════════════════════════════════════
        for window in params.windows:
            if current_step == window.trigger_step:
                # 触发扰动：记录触发步数并初始化
                self._trigger_step = window.trigger_step
                self._current_add_value = 0.0
                self._is_disturbed = True
                logger.info(
                    "[LoadAddGrid] Step %d: 开始线性爬升，目标峰值 %.3f Mvar",
                    current_step,
                    self._target_add_value,
                )
                # 立即应用第一步增量
                self._update_load_add(env, ctx, params, current_step)
                return

            if self._is_disturbed and self._trigger_step is not None:
                # 扰动期间：持续更新负载
                if current_step < window.restore_step:
                    self._update_load_add(env, ctx, params, current_step)
                elif current_step == window.restore_step:
                    # 到达恢复点：确保归零
                    self._finalize_ramp(env, ctx)
                    self._is_disturbed = False
                    self._trigger_step = None
                return

    # ════════════════════════════════════════════════════════════════
    # 线性爬升逻辑（LOAD_ADD）
    # ════════════════════════════════════════════════════════════════

    def _get_ramp_profile(self, params: LoadAddGridParams) -> tuple[int, int, int]:
        """获取线性爬升配置（避免 0 步导致除零）"""
        ramp_up = max(1, params.ramp_up_steps)
        hold = max(0, params.hold_steps)
        ramp_down = max(1, params.ramp_down_steps)
        return ramp_up, hold, ramp_down

    def _calc_target_add_value(
        self, target_value: float, elapsed: int, ramp_up: int, hold: int, ramp_down: int
    ) -> float:
        """根据 elapsed 计算当前目标负载值"""
        if elapsed < ramp_up:
            # 爬升阶段：线性增加
            return target_value * (elapsed + 1) / ramp_up
        elif elapsed < ramp_up + hold:
            # 维持阶段：保持峰值
            return target_value
        elif elapsed < ramp_up + hold + ramp_down:
            # 降低阶段：线性减少
            down_index = elapsed - (ramp_up + hold) + 1
            return target_value * (1 - down_index / ramp_down)
        else:
            # 已结束：归零
            return 0.0

    def _update_load_add(
        self,
        env: "MMARLMapdnEnv",
        ctx: dict[str, Any],
        params: LoadAddGridParams,
        current_step: int,
    ) -> None:
        """按线性曲线更新负载（只应用增量差值）"""
        if self._trigger_step is None:
            return

        elapsed = current_step - self._trigger_step
        ramp_up, hold, ramp_down = self._get_ramp_profile(params)
        target_value = self._calc_target_add_value(
            self._target_add_value, elapsed, ramp_up, hold, ramp_down
        )

        delta = target_value - self._current_add_value
        if abs(delta) < 1e-12:
            return

        # 应用增量
        self._apply_load_add(env, ctx, delta)
        self._current_add_value = target_value

    def _finalize_ramp(self, env: "MMARLMapdnEnv", ctx: dict[str, Any]) -> None:
        """结束线性爬升并确保归零"""
        if abs(self._current_add_value) > 1e-12:
            # 强制归零
            self._apply_load_add(env, ctx, -self._current_add_value)
            logger.info(
                "[LoadAddGrid] Step %d: 线性爬升结束，归零 %.6f",
                ctx.get("step", 0),
                self._current_add_value,
            )
        self._current_add_value = 0.0

    def _apply_load_add(
        self, env: "MMARLMapdnEnv", ctx: dict[str, Any], add_value: float
    ) -> None:
        """应用负载增量：创建并触发 LoadAddEvent"""
        current_step = ctx.get("step", 0)

        # 创建 LoadAddEvent
        event = LoadAddEvent(
            params=LoadAddParams(
                trigger_step=current_step,
                add_value=add_value,
            ),
        )

        # 触发事件（直接调用 after_step，因为 LoadAddEvent 在 after_step 中实现）
        event.after_step(env, {}, ctx)


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "LoadAddGridPlaybook",
    "LoadAddGridParams",
    "LoadAddParameterGrid",
    "DisturbanceWindow",
]
