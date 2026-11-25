"""
MAPDN 混合网格测试 Playbook：Eval/Render 用

特性：
- 复用现有网格配置，同时支持 load_add / outage / q_limit_derate
- 支持 load_add 与 q_limit_derate 复合，作为更硬的第三工况
- 单窗口扰动：50~150
- 在 restore_step 时恢复正常状态
- 240 步 episode
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from common_logger import get_logger

from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.envs.mapdn.mmarl.events import LoadAddEvent, LoadAddParams
from mmarl.framework.envs.mapdn.mmarl.playbooks.base_playbook import (
    MapdnBasePlaybook,
)
from mmarl_custom.customized_envs.mapdn_transient.overrides.load_add_grid_playbook import (
    DisturbanceWindow,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.mapdn.mmarl.mmarl_mapdn_env import MMARLMapdnEnv


@dataclass
class MapdnGridEntry:
    """参数网格条目。"""

    load_add_value: float | None
    outage_agent_idx: int | None
    outage_reduction: float | None
    q_limit_agent_idx: int | None = None
    q_limit_reduction: float | None = None


@dataclass
class MapdnGridParams(BasePlaybookParams):
    """
    MAPDN 混合网格测试 Playbook 参数。

    默认行为保持兼容：
    - 自动生成 load_add-only 与 outage-only 条目

    扩展：
    - q_limit_agent_indices / q_limit_reduction 用于自动生成 q-limit-only 条目
    - custom_entries 用于显式指定复合条目，例如 load_add + q_limit_derate
    """

    num_load_groups: int = 10
    add_value_min: float = 0.0
    add_value_max: float = 1.0
    outage_agent_indices: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5])
    outage_reduction: float = 0.8
    q_limit_agent_indices: list[int] = field(default_factory=list)
    q_limit_reduction: float = 0.8
    custom_entries: list[MapdnGridEntry] = field(default_factory=list)
    windows: list[DisturbanceWindow] = field(
        default_factory=lambda: [DisturbanceWindow(trigger_step=50, restore_step=150)]
    )
    ramp_up_steps: int = 2
    hold_steps: int = 100
    ramp_down_steps: int = 1


class MapdnParameterGrid:
    """MAPDN 混合参数网格。"""

    def __init__(self, params: MapdnGridParams) -> None:
        self.params = params
        self.grid: list[MapdnGridEntry] = []

        if params.custom_entries:
            self.grid.extend(params.custom_entries)
            return

        n = params.num_load_groups
        if n > 0:
            if n == 1:
                load_values = [params.add_value_min]
            else:
                load_values = [
                    params.add_value_min
                    + i * (params.add_value_max - params.add_value_min) / (n - 1)
                    for i in range(n)
                ]
            for add_value in load_values:
                self.grid.append(
                    MapdnGridEntry(
                        load_add_value=add_value,
                        outage_agent_idx=None,
                        outage_reduction=None,
                    )
                )

        for agent_idx in params.outage_agent_indices:
            self.grid.append(
                MapdnGridEntry(
                    load_add_value=None,
                    outage_agent_idx=agent_idx,
                    outage_reduction=params.outage_reduction,
                )
            )

        for agent_idx in params.q_limit_agent_indices:
            self.grid.append(
                MapdnGridEntry(
                    load_add_value=None,
                    outage_agent_idx=None,
                    outage_reduction=None,
                    q_limit_agent_idx=agent_idx,
                    q_limit_reduction=params.q_limit_reduction,
                )
            )

    def get_by_index(self, idx: int) -> MapdnGridEntry:
        return self.grid[idx % len(self.grid)]

    def total(self) -> int:
        return len(self.grid)


class MapdnGridPlaybook(MapdnBasePlaybook):
    """MAPDN 混合网格测试 Playbook。"""

    def __init__(self, name: str, params: MapdnGridParams | None = None) -> None:
        if params is None:
            params = MapdnGridParams()
        super().__init__(name, params=params)

        self._grid = MapdnParameterGrid(params)
        self._current_entry: MapdnGridEntry | None = None
        self._is_disturbed: bool = False
        self._outage_active: bool = False
        self._q_limit_active: bool = False
        self._target_add_value: float = 0.0
        self._current_add_value: float = 0.0
        self._trigger_step: int | None = None

    def get_events(self) -> list[EventSpec]:
        return []

    def on_reset(self, env: "MMARLMapdnEnv", ctx: dict[str, Any]) -> None:
        rank = ctx.get("env_rank", 0)
        episode_count = ctx.get("episode_count", 1)

        total = self._grid.total()
        if total <= 0:
            raise ValueError("MapdnGridPlaybook 至少需要一个参数条目")

        if rank == 0:
            combination_idx = (episode_count - 1) % total
        else:
            combination_idx = rank % total

        self._current_entry = self._grid.get_by_index(combination_idx)
        self._is_disturbed = False
        self._outage_active = False
        self._q_limit_active = False
        self._target_add_value = 0.0
        self._current_add_value = 0.0
        self._trigger_step = None

        entry = self._current_entry
        desc_parts: list[str] = []
        if entry.load_add_value is not None:
            desc_parts.append(f"LoadAdd={entry.load_add_value:.3f} Mvar")
        if entry.outage_agent_idx is not None:
            desc_parts.append(
                f"Outage(Agent{entry.outage_agent_idx}, {entry.outage_reduction:.0%})"
            )
        if entry.q_limit_agent_idx is not None:
            desc_parts.append(
                f"QLimitDerate(Agent{entry.q_limit_agent_idx}, {entry.q_limit_reduction:.0%})"
            )
        desc = " + ".join(desc_parts) if desc_parts else "NoDisturbance"

        logger.info(
            "[MapdnGrid] Episode %d, Rank %d (组合 %d/%d): %s",
            episode_count,
            rank,
            combination_idx + 1,
            total,
            desc,
        )

    def before_step(
        self,
        env: "MMARLMapdnEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        current_step = ctx.get("step", 0)
        params = self.params
        assert isinstance(params, MapdnGridParams)

        root_env = env.root_env
        if root_env is None or self._current_entry is None:
            return

        entry = self._current_entry
        for window in params.windows:
            if current_step == window.trigger_step:
                if entry.load_add_value is not None:
                    self._trigger_step = window.trigger_step
                    self._target_add_value = entry.load_add_value
                    self._current_add_value = 0.0
                    self._is_disturbed = True
                    logger.info(
                        "[MapdnGrid] Step %d: 开始 LoadAdd 线性爬升，目标峰值 %.3f Mvar",
                        current_step,
                        self._target_add_value,
                    )
                    self._update_load_add(env, ctx, params, current_step)

                if entry.outage_agent_idx is not None:
                    self._apply_outage(
                        env, entry.outage_agent_idx, entry.outage_reduction or 0.8
                    )
                    self._outage_active = True
                    logger.info(
                        "[MapdnGrid] Step %d: 应用 Outage Agent%d (%.0f%%)",
                        current_step,
                        entry.outage_agent_idx,
                        (entry.outage_reduction or 0.8) * 100,
                    )

                if entry.q_limit_agent_idx is not None:
                    self._apply_q_limit_derate(
                        env,
                        entry.q_limit_agent_idx,
                        entry.q_limit_reduction or 0.8,
                    )
                    self._q_limit_active = True
                    logger.info(
                        "[MapdnGrid] Step %d: 应用 QLimitDerate Agent%d (%.0f%%)",
                        current_step,
                        entry.q_limit_agent_idx,
                        (entry.q_limit_reduction or 0.8) * 100,
                    )

            if self._is_disturbed and self._trigger_step is not None:
                if current_step < window.restore_step:
                    self._update_load_add(env, ctx, params, current_step)
                elif current_step == window.restore_step:
                    self._finalize_load_ramp(env, ctx)
                    self._is_disturbed = False
                    self._trigger_step = None

            if self._outage_active and entry.outage_agent_idx is not None:
                if current_step < window.restore_step:
                    self._scale_action(actions, entry.outage_agent_idx, entry.outage_reduction)
                elif current_step == window.restore_step:
                    self._remove_outage(env, entry.outage_agent_idx)
                    self._outage_active = False
                    logger.info(
                        "[MapdnGrid] Step %d: 移除 Outage Agent%d",
                        current_step,
                        entry.outage_agent_idx,
                    )

            if current_step == window.restore_step:
                if self._q_limit_active and entry.q_limit_agent_idx is not None:
                    self._restore_q_limit_derate(env, entry.q_limit_agent_idx)
                    self._q_limit_active = False
                    logger.info(
                        "[MapdnGrid] Step %d: 恢复 QLimitDerate Agent%d",
                        current_step,
                        entry.q_limit_agent_idx,
                    )
                return

    def _get_ramp_profile(self, params: MapdnGridParams) -> tuple[int, int, int]:
        ramp_up = max(1, params.ramp_up_steps)
        hold = max(0, params.hold_steps)
        ramp_down = max(1, params.ramp_down_steps)
        return ramp_up, hold, ramp_down

    def _calc_target_add_value(
        self, target_value: float, elapsed: int, ramp_up: int, hold: int, ramp_down: int
    ) -> float:
        if elapsed < ramp_up:
            return target_value * (elapsed + 1) / ramp_up
        if elapsed < ramp_up + hold:
            return target_value
        if elapsed < ramp_up + hold + ramp_down:
            down_index = elapsed - (ramp_up + hold) + 1
            return target_value * (1 - down_index / ramp_down)
        return 0.0

    def _update_load_add(
        self,
        env: "MMARLMapdnEnv",
        ctx: dict[str, Any],
        params: MapdnGridParams,
        current_step: int,
    ) -> None:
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

        self._apply_load_add(env, ctx, delta)
        self._current_add_value = target_value

    def _finalize_load_ramp(self, env: "MMARLMapdnEnv", ctx: dict[str, Any]) -> None:
        if abs(self._current_add_value) > 1e-12:
            self._apply_load_add(env, ctx, -self._current_add_value)
            logger.info(
                "[MapdnGrid] Step %d: LoadAdd 线性爬升结束，归零 %.6f",
                ctx.get("step", 0),
                self._current_add_value,
            )
        self._current_add_value = 0.0

    def _apply_load_add(
        self, env: "MMARLMapdnEnv", ctx: dict[str, Any], add_value: float
    ) -> None:
        current_step = ctx.get("step", 0)
        event = LoadAddEvent(
            params=LoadAddParams(
                trigger_step=current_step,
                add_value=add_value,
            ),
        )
        event.after_step(env, {}, ctx)

    def _scale_action(
        self,
        actions: list[Any],
        agent_idx: int,
        reduction: float | None,
    ) -> None:
        """直接在 eval/grid playbook 中对动作做缩放或放大。"""
        if reduction is None:
            reduction = 0.8
        if 0 <= agent_idx < len(actions):
            actions[agent_idx] = actions[agent_idx] * (1 - reduction)

    def _apply_outage(
        self, env: "MMARLMapdnEnv", agent_idx: int, reduction: float
    ) -> None:
        from .interface import MapdnTransientCurriculumInterface

        if isinstance(env, MapdnTransientCurriculumInterface):
            env.set_outage_status(agent_idx, True)

    def _remove_outage(self, env: "MMARLMapdnEnv", agent_idx: int) -> None:
        from .interface import MapdnTransientCurriculumInterface

        if isinstance(env, MapdnTransientCurriculumInterface):
            env.set_outage_status(agent_idx, False)

    def _apply_q_limit_derate(
        self, env: "MMARLMapdnEnv", agent_idx: int, reduction: float
    ) -> None:
        from .interface import MapdnTransientCurriculumInterface

        if isinstance(env, MapdnTransientCurriculumInterface):
            env.apply_q_limit_derate(agent_idx, reduction)

    def _restore_q_limit_derate(self, env: "MMARLMapdnEnv", agent_idx: int) -> None:
        from .interface import MapdnTransientCurriculumInterface

        if isinstance(env, MapdnTransientCurriculumInterface):
            env.restore_q_limit_derate(agent_idx)


__all__ = [
    "MapdnGridPlaybook",
    "MapdnGridParams",
    "MapdnGridEntry",
    "MapdnParameterGrid",
    "DisturbanceWindow",
]
