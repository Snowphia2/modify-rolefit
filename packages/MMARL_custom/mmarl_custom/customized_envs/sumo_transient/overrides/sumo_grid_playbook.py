"""
SUMO 参数网格测试 Playbook：Eval/Render 用

特性：
- 8 组参数网格：5 个流量激增强度 + 3 个车道关闭
- 双窗口扰动（与 MultiWalker 对齐）
- 在 restore_step 时恢复正常状态

设计原则：
- 基于 rank/episode_count 分配参数组合
- 在 trigger_step 时应用扰动，在 restore_step 时恢复
"""

from typing import Any, TYPE_CHECKING
from dataclasses import dataclass, field

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.sumo.mmarl.playbooks.base_playbook import (
    SumoBasePlaybook,
)
from mmarl.framework.envs.sumo.mmarl.events import (
    TrafficSurgeEvent,
    TrafficSurgeParams,
)
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.sumo.mmarl.mmarl_sumo_env import MMARLSumoEnv


# ════════════════════════════════════════════════════════════════
# 参数配置
# ════════════════════════════════════════════════════════════════


@dataclass
class DisturbanceWindow:
    """扰动窗口"""

    trigger_step: int  # 开始扰动
    restore_step: int  # 恢复正常


@dataclass
class SumoGridEntry:
    """参数网格条目"""

    surge_num_vehicles: int | None  # 流量激增车辆数（None 表示不启用）
    lane_id: str | None  # 车道关闭的车道 ID（None 表示不启用）


@dataclass
class SumoGridParams(BasePlaybookParams):
    """
    SUMO 参数网格测试 Playbook 参数

    :param num_surge_groups: 流量激增组数（等步长分布在 surge_min ~ surge_max）
    :param surge_min: 流量激增最小车辆数
    :param surge_max: 流量激增最大车辆数
    :param lane_ids: 车道关闭的车道 ID 列表
    :param windows: 扰动窗口列表
    :param forced_combination_idx: 强制使用的参数组合索引（None 表示按 rank/episode 自动分配）
    """

    num_surge_groups: int = 5
    surge_min: int = 20
    surge_max: int = 100
    lane_ids: list[str] = field(default_factory=lambda: ["A2B2_1"])
    windows: list[DisturbanceWindow] = field(
        default_factory=lambda: [
            DisturbanceWindow(trigger_step=200, restore_step=700),
            DisturbanceWindow(trigger_step=1200, restore_step=1700),
        ]
    )
    forced_combination_idx: int | None = None


# ════════════════════════════════════════════════════════════════
# 参数网格生成器
# ════════════════════════════════════════════════════════════════


class SumoParameterGrid:
    """
    SUMO 参数网格：生成参数组合

    - 5 个流量激增强度（20 ~ 100 等步长）
    - 3 个车道关闭（如果只有一个车道，重复使用）
    """

    def __init__(self, params: SumoGridParams) -> None:
        self.params = params
        self.grid: list[SumoGridEntry] = []

        # ════════════════════════════════════════════════════════════════
        # 5 个流量激增强度
        # ════════════════════════════════════════════════════════════════
        n = params.num_surge_groups
        for i in range(n):
            # 处理边界情况：n=1 时直接使用 surge_min
            if n == 1:
                num_vehicles = params.surge_min
            else:
                num_vehicles = int(
                    params.surge_min
                    + i * (params.surge_max - params.surge_min) / (n - 1)
                )
            self.grid.append(
                SumoGridEntry(
                    surge_num_vehicles=num_vehicles,
                    lane_id=None,
                )
            )

        # ════════════════════════════════════════════════════════════════
        # 3 个车道关闭（循环使用 lane_ids）
        # ════════════════════════════════════════════════════════════════
        for i in range(3):
            lane_id = params.lane_ids[i % len(params.lane_ids)]
            self.grid.append(
                SumoGridEntry(
                    surge_num_vehicles=None,
                    lane_id=lane_id,
                )
            )

    def get_by_index(self, idx: int) -> SumoGridEntry:
        """根据索引获取参数（循环映射）"""
        return self.grid[idx % len(self.grid)]

    def total(self) -> int:
        """参数组合总数"""
        return len(self.grid)


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class SumoGridPlaybook(SumoBasePlaybook):
    """
    SUMO 参数网格测试 Playbook：Eval/Render 用

    特性：
    - 8 组参数网格（5 个流量激增 + 3 个车道关闭）
    - 双窗口扰动（200-700, 1200-1700）
    - 在 restore_step 时恢复正常状态
    """

    def __init__(self, name: str, params: SumoGridParams | None = None) -> None:
        if params is None:
            params = SumoGridParams()
        super().__init__(name, params=params)

        self._grid = SumoParameterGrid(params)

        # 当前 episode 的参数
        self._current_entry: SumoGridEntry | None = None
        # 当前扰动状态（用于恢复）
        self._is_disturbed: bool = False
        self._current_lane_id: str | None = None  # 当前关闭的车道 ID（代表 edge）
        self._closed_lane_ids: list[str] = []  # 实际关闭的所有 lane ID（整条 edge）

    def get_events(self) -> list["EventSpec"]:
        """扰动在 before_step 中动态应用"""
        return []

    def on_reset(self, env: "MMARLSumoEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时根据 rank/episode_count 设置参数"""
        rank = ctx.get("env_rank", 0)
        episode_count = ctx.get("episode_count", 1)
        params = self.params
        assert isinstance(params, SumoGridParams)

        # 计算参数组合索引
        total = self._grid.total()
        if params.forced_combination_idx is not None:
            combination_idx = params.forced_combination_idx % total
            mode_desc = f"forced={params.forced_combination_idx}"
        elif rank == 0:
            combination_idx = (episode_count - 1) % total
            mode_desc = 'episode-rotation'
        else:
            combination_idx = rank % total
            mode_desc = 'rank-rotation'

        self._current_entry = self._grid.get_by_index(combination_idx)
        self._is_disturbed = False
        self._current_lane_id = None
        self._closed_lane_ids = []

        # 日志
        entry = self._current_entry
        if entry.surge_num_vehicles is not None:
            desc = f"TrafficSurge={entry.surge_num_vehicles}veh"
        elif entry.lane_id is not None:
            desc = f"LaneClose={entry.lane_id}"
        else:
            desc = "None"

        logger.info(
            "[SumoGrid] Episode %d, Rank %d (组合 %d/%d, %s): %s",
            episode_count,
            rank,
            combination_idx,
            total - 1,
            mode_desc,
            desc,
        )

    def before_step(
        self,
        env: "MMARLSumoEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """Step 前检查是否需要触发或恢复扰动"""
        current_step = ctx.get("step", 0)
        params = self.params
        assert isinstance(params, SumoGridParams)

        if self._current_entry is None:
            return

        # ════════════════════════════════════════════════════════════════
        # 检查是否需要触发或恢复扰动
        # ════════════════════════════════════════════════════════════════
        should_restore = False

        for window in params.windows:
            if current_step == window.trigger_step:
                # 触发扰动
                self._apply_disturbance(env, ctx)
                self._is_disturbed = True
                return
            elif current_step == window.restore_step:
                # 恢复正常
                should_restore = True
                break

        if should_restore and self._is_disturbed:
            self._restore_normal(env, ctx)
            self._is_disturbed = False

    def _apply_disturbance(self, env: "MMARLSumoEnv", ctx: dict[str, Any]) -> None:
        """应用扰动"""
        entry = self._current_entry
        if entry is None:
            return

        current_step = ctx.get("step", 0)

        if entry.surge_num_vehicles is not None:
            # 流量激增扰动
            event = TrafficSurgeEvent(
                params=TrafficSurgeParams(
                    trigger_step=current_step,
                    num_vehicles=entry.surge_num_vehicles,
                    route_ids=None,  # 随机选择所有可用路由
                ),
            )
            event.after_step(env, {}, ctx)
            logger.info(
                "[SumoGrid] Step %d: 应用 TrafficSurge %d 辆",
                current_step,
                entry.surge_num_vehicles,
            )
        elif entry.lane_id is not None:
            # ═══════════════════════════════════════════════════════════════
            # LaneClose 扰动：关闭 entry.lane_id 所在 edge 的 *全部* 车道
            # （单向封闭，反向 edge 不动）。
            #
            # 设计考量：原先只关单条 lane，但同一个 edge 还有另一条 lane 可走，
            # 瓶颈不成立，队列累积不到相变临界（实测峰值仅 38 辆）。关整条
            # 单向 edge 对应"事故占据全部东向车道 / 单向大修"，既能制造链式
            # 压力，又保留反向绕行路径，让信号呈现稳态→暂态→崩溃的渐进形态。
            # ═══════════════════════════════════════════════════════════════
            self._current_lane_id = entry.lane_id
            edge_name = (
                entry.lane_id.rsplit("_", 1)[0]
                if "_" in entry.lane_id
                else entry.lane_id
            )
            sumo = env.root_env.sumo  # type: ignore[assignment]
            num_lanes = int(sumo.edge.getLaneNumber(edge_name))  # type: ignore[attr-defined]
            closed_lanes = [f"{edge_name}_{i}" for i in range(num_lanes)]

            for lane_id in closed_lanes:
                sumo.lane.setDisallowed(lane_id, ["all"])  # type: ignore[attr-defined]
            self._closed_lane_ids = closed_lanes

            # 对途径该 edge 的车辆做重路由，避免它们顶着封路继续开过来
            vehicle_ids = sumo.vehicle.getIDList()  # type: ignore[attr-defined]
            for vehId in vehicle_ids:
                route = sumo.vehicle.getRoute(vehId)  # type: ignore[attr-defined]
                if edge_name in route:
                    sumo.vehicle.rerouteEffort(vehId)  # type: ignore[attr-defined]

            logger.info(
                "[SumoGrid] Step %d: 应用 LaneClose edge=%s (关闭 %d 条车道)",
                current_step,
                edge_name,
                num_lanes,
            )

    def _restore_normal(self, env: "MMARLSumoEnv", ctx: dict[str, Any]) -> None:
        """恢复正常状态"""
        entry = self._current_entry
        if entry is None:
            return

        current_step = ctx.get("step", 0)

        if entry.surge_num_vehicles is not None:
            # 流量激增不需要显式恢复，车辆会自然完成行程
            logger.info(
                "[SumoGrid] Step %d: 流量激增车辆将自然完成行程",
                current_step,
            )
        elif entry.lane_id is not None and self._closed_lane_ids:
            # ─── 恢复整条 edge 的所有 lane ───────────────────────────────
            sumo = env.root_env.sumo  # type: ignore[assignment]
            for lane_id in self._closed_lane_ids:
                sumo.lane.setDisallowed(lane_id, [])  # type: ignore[attr-defined]

            edge_name = (
                self._current_lane_id.rsplit("_", 1)[0]
                if self._current_lane_id and "_" in self._current_lane_id
                else self._current_lane_id or ""
            )

            # 给仍在绕路的车辆一次机会切回最短路径
            vehicle_ids = sumo.vehicle.getIDList()  # type: ignore[attr-defined]
            for vehId in vehicle_ids:
                route = sumo.vehicle.getRoute(vehId)  # type: ignore[attr-defined]
                if edge_name in route:
                    sumo.vehicle.rerouteEffort(vehId)  # type: ignore[attr-defined]

            logger.info(
                "[SumoGrid] Step %d: 恢复 edge=%s (开放 %d 条车道)",
                current_step,
                edge_name,
                len(self._closed_lane_ids),
            )
            self._current_lane_id = None
            self._closed_lane_ids = []


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "SumoGridPlaybook",
    "SumoGridParams",
    "SumoGridEntry",
    "SumoParameterGrid",
    "DisturbanceWindow",
]
