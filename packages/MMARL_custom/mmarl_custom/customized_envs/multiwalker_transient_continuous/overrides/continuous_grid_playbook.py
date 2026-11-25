"""
连续参数网格测试 Playbook：Eval/Render 用

特性：
- 15 组参数网格：12 个连续权重 + 3 个 outage
- 双窗口扰动：200-700 和 1200-1700
- 在 restore_step 时恢复正常状态
- 2000 步 episode

设计原则：
- 基于 rank/episode_count 分配参数组合
- 在 trigger_step 时应用扰动，在 restore_step 时恢复
"""

from typing import Any, TYPE_CHECKING
from dataclasses import dataclass, field

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class DisturbanceWindow:
    """扰动窗口"""

    trigger_step: int  # 开始扰动
    restore_step: int  # 恢复正常


@dataclass
class ContinuousGridEntry:
    """参数网格条目"""

    weight_ratio: float | None  # Weight 倍率（None 表示使用默认 1.0）
    outage_walker_idx: int | None  # Outage Walker 索引（None 表示不启用）
    outage_reduction: float | None  # Outage 降额因子（None 表示不启用）


@dataclass
class ContinuousGridParams(BasePlaybookParams):
    """
    连续参数网格测试 Playbook 参数

    :param num_weight_groups: 权重组数（等步长分布在 weight_min ~ weight_max）
    :param weight_min: 权重最小值
    :param weight_max: 权重最大值
    :param outage_walker_indices: Outage Walker 索引列表
    :param outage_reduction: Outage 降额因子（固定 0.8）
    :param windows: 扰动窗口列表
    """

    num_weight_groups: int = 12
    weight_min: float = 0.2
    weight_max: float = 2.0
    outage_walker_indices: list[int] = field(default_factory=lambda: [0, 1, 2])
    outage_reduction: float = 0.8
    explicit_entries: list[ContinuousGridEntry] | None = None
    windows: list[DisturbanceWindow] = field(
        default_factory=lambda: [
            DisturbanceWindow(trigger_step=200, restore_step=700),
            DisturbanceWindow(trigger_step=1200, restore_step=1700),
        ]
    )


# ════════════════════════════════════════════════════════════════
# 参数网格生成器
# ════════════════════════════════════════════════════════════════


class ContinuousParameterGrid:
    """
    连续参数网格：生成 15 组参数

    - 12 个连续权重值（0.2 ~ 2.0 等步长）
    - 3 个 outage（Walker 0, 1, 2，固定 80% 降频）
    """

    def __init__(self, params: ContinuousGridParams) -> None:
        self.params = params
        self.grid: list[ContinuousGridEntry] = []

        # ════════════════════════════════════════════════════════════════
        # 12 个连续权重值
        # ════════════════════════════════════════════════════════════════
        n = params.num_weight_groups
        for i in range(n):
            ratio = params.weight_min + i * (params.weight_max - params.weight_min) / (
                n - 1
            )
            self.grid.append(
                ContinuousGridEntry(
                    weight_ratio=ratio,
                    outage_walker_idx=None,
                    outage_reduction=None,
                )
            )

        # ════════════════════════════════════════════════════════════════
        # 3 个 outage（固定 80% 降频）
        # ════════════════════════════════════════════════════════════════
        for walker_idx in params.outage_walker_indices:
            self.grid.append(
                ContinuousGridEntry(
                    weight_ratio=None,  # 使用默认 1.0
                    outage_walker_idx=walker_idx,
                    outage_reduction=params.outage_reduction,
                )
            )

    def get_by_index(self, idx: int) -> ContinuousGridEntry:
        """根据索引获取参数（循环映射）"""
        return self.grid[idx % len(self.grid)]

    def total(self) -> int:
        """参数组合总数"""
        return len(self.grid)


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class ContinuousGridPlaybook(MultiWalkerBasePlaybook):
    """
    连续参数网格测试 Playbook：Eval/Render 用

    特性：
    - 15 组参数网格
    - 双窗口扰动（200-700, 1200-1700）
    - 在 restore_step 时恢复正常状态
    """

    def __init__(self, name: str, params: ContinuousGridParams | None = None) -> None:
        if params is None:
            params = ContinuousGridParams()
        super().__init__(name, params=params)

        self._grid = ContinuousParameterGrid(params)
        if params.explicit_entries is not None:
            self._grid.grid = list(params.explicit_entries)
        self._initial_package_mass: float | None = None

        # 当前 episode 的参数
        self._current_entry: ContinuousGridEntry | None = None
        # 当前扰动状态（用于恢复）
        self._is_disturbed: bool = False

    def get_events(self) -> list["EventSpec"]:
        """扰动在 before_step 中动态应用"""
        return []

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时根据 rank/episode_count 设置参数"""
        rank = ctx.get("env_rank", 0)
        episode_count = ctx.get("episode_count", 1)

        # 计算参数组合索引
        total = self._grid.total()
        if rank == 0:
            combination_idx = (episode_count - 1) % total
        else:
            combination_idx = rank % total

        self._current_entry = self._grid.get_by_index(combination_idx)
        self._is_disturbed = False

        # 记录初始质量
        if env.root_env is not None:
            if hasattr(env.root_env, "package") and env.root_env.package is not None:
                self._initial_package_mass = env.root_env.package.mass

        # 日志
        entry = self._current_entry
        if entry.weight_ratio is not None:
            desc = f"Weight={entry.weight_ratio:.3f}"
        else:
            desc = (
                f"Outage(Walker{entry.outage_walker_idx}, {entry.outage_reduction:.0%})"
            )

        logger.info(
            "[ContinuousGrid] Episode %d, Rank %d (组合 %d/%d): %s",
            episode_count,
            rank,
            combination_idx + 1,  # 显示人类计数（1-based）
            total,                 # 总数
            desc,
        )

    def before_step(
        self,
        env: "MMARLMultiWalkerEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """Step 前检查是否需要触发或恢复扰动"""
        current_step = ctx.get("step", 0)
        params = self.params
        assert isinstance(params, ContinuousGridParams)

        root_env = env.root_env
        if root_env is None or self._current_entry is None:
            return

        # ════════════════════════════════════════════════════════════════
        # 检查是否需要触发或恢复扰动
        # ════════════════════════════════════════════════════════════════
        should_restore = False

        for window in params.windows:
            if current_step == window.trigger_step:
                # 触发扰动
                self._apply_disturbance(root_env, ctx)
                self._is_disturbed = True
                return
            elif current_step == window.restore_step:
                # 恢复正常
                should_restore = True
                break

        if should_restore and self._is_disturbed:
            self._restore_normal(root_env, ctx)
            self._is_disturbed = False

    def _apply_disturbance(self, root_env: Any, ctx: dict[str, Any]) -> None:
        """应用扰动"""
        entry = self._current_entry
        if entry is None:
            return

        if entry.weight_ratio is not None:
            # Weight 扰动
            self._apply_weight_change(root_env, entry.weight_ratio)
            logger.info(
                "[ContinuousGrid] Step %d: 应用 WeightChange %.3f",
                ctx.get("step", 0),
                entry.weight_ratio,
            )
        elif entry.outage_walker_idx is not None and entry.outage_reduction is not None:
            # Outage 扰动
            self._apply_outage(
                root_env, entry.outage_walker_idx, entry.outage_reduction
            )
            logger.info(
                "[ContinuousGrid] Step %d: 应用 Outage Walker%d (%.0f%%)",
                ctx.get("step", 0),
                entry.outage_walker_idx,
                entry.outage_reduction * 100,
            )

    def _restore_normal(self, root_env: Any, ctx: dict[str, Any]) -> None:
        """恢复正常状态"""
        entry = self._current_entry
        if entry is None:
            return

        if entry.weight_ratio is not None:
            # 恢复默认重量
            self._apply_weight_change(root_env, 1.0)
            logger.info(
                "[ContinuousGrid] Step %d: 恢复正常重量 1.0",
                ctx.get("step", 0),
            )
        elif entry.outage_walker_idx is not None:
            # 移除 Outage
            self._remove_outage(root_env, entry.outage_walker_idx)
            logger.info(
                "[ContinuousGrid] Step %d: 移除 Outage Walker%d",
                ctx.get("step", 0),
                entry.outage_walker_idx,
            )

    def _apply_weight_change(self, root_env: Any, weight_ratio: float) -> None:
        """修改包裹重量"""
        if root_env is None:
            return

        if not hasattr(root_env, "package") or root_env.package is None:
            return

        DEFAULT_PACKAGE_MASS = 4.57
        if self._initial_package_mass is None:
            self._initial_package_mass = DEFAULT_PACKAGE_MASS

        # 更新状态变量
        from .mw_continuous_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.package_weight = weight_ratio

        # 更新物理质量
        root_env.package.mass = self._initial_package_mass * weight_ratio

    def _apply_outage(
        self, root_env: Any, walker_idx: int, motor_reduction: float
    ) -> None:
        """应用 Outage"""
        from .mw_continuous_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.outage_status[walker_idx] = True
            root_env.outage_reduction[walker_idx] = motor_reduction

    def _remove_outage(self, root_env: Any, walker_idx: int) -> None:
        """移除 Outage"""
        from .mw_continuous_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.outage_status[walker_idx] = False
            root_env.outage_reduction[walker_idx] = 0.0


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "ContinuousGridPlaybook",
    "ContinuousGridParams",
    "ContinuousGridEntry",
    "ContinuousParameterGrid",
    "DisturbanceWindow",
]
