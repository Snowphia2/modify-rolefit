"""固定窗口 Walker 故障 Playbook。"""

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from common_logger import get_logger
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


@dataclass
class FixedWindowOutageEntry:
    """单个 walker 的故障窗口配置。"""

    walker_idx: int
    trigger_step: int
    restore_step: int
    outage_reduction: float


@dataclass
class FixedWindowOutageParams(BasePlaybookParams):
    """固定窗口故障参数。"""

    trigger_step: int = 200
    restore_step: int = 500
    outage_reduction: float = 0.3
    outage_walker_idx: int | None = 1
    outage_walker_indices: list[int] = field(default_factory=list)
    randomize_walker: bool = False
    randomize_count: int = 1
    walker_indices: list[int] = field(default_factory=lambda: [0, 1, 2])
    outage_schedule: list[FixedWindowOutageEntry] = field(default_factory=list)
    outage_schedule_candidates: list[list[FixedWindowOutageEntry]] = field(
        default_factory=list
    )


class FixedWindowOutagePlaybook(MultiWalkerBasePlaybook):
    """在每个 episode 的固定窗口内给一个或多个 walker 施加故障。"""

    def __init__(self, name: str, params: FixedWindowOutageParams | None = None) -> None:
        if params is None:
            params = FixedWindowOutageParams()
        super().__init__(name, params=params)
        self._current_walker_indices: list[int] = []
        self._is_disturbed = False
        self._active_schedule: list[FixedWindowOutageEntry] = []
        self._schedule_applied: list[bool] = []

    def get_events(self) -> list[EventSpec]:
        """扰动在 before_step 中动态应用。"""
        return []

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """重置时为本 episode 选择受影响 walker。"""
        params = self.params
        assert isinstance(params, FixedWindowOutageParams)

        self._is_disturbed = False
        self._current_walker_indices = []

        if params.outage_schedule_candidates:
            self._active_schedule = list(random.choice(params.outage_schedule_candidates))
        else:
            self._active_schedule = list(params.outage_schedule)
        self._schedule_applied = [False] * len(self._active_schedule)

        if self._active_schedule:
            self._current_walker_indices = [
                entry.walker_idx for entry in self._active_schedule
            ]
            logger.info(
                "[FixedWindowOutage] Episode %d, Rank %d: schedule=%s",
                ctx.get("episode_count", 1),
                ctx.get("env_rank", 0),
                [
                    (
                        entry.walker_idx,
                        entry.outage_reduction,
                        entry.trigger_step,
                        entry.restore_step,
                    )
                    for entry in self._active_schedule
                ],
            )
            return

        if params.randomize_walker:
            self._current_walker_indices = random.sample(
                params.walker_indices,
                k=min(max(params.randomize_count, 1), len(params.walker_indices)),
            )
        elif params.outage_walker_indices:
            self._current_walker_indices = list(dict.fromkeys(params.outage_walker_indices))
        elif params.outage_walker_idx is not None:
            self._current_walker_indices = [params.outage_walker_idx]
        elif params.walker_indices:
            self._current_walker_indices = [params.walker_indices[0]]
        else:
            self._current_walker_indices = []

        logger.info(
            "[FixedWindowOutage] Episode %d, Rank %d: walkers=%s, reduction=%.0f%%, window=%d-%d",
            ctx.get("episode_count", 1),
            ctx.get("env_rank", 0),
            self._current_walker_indices,
            params.outage_reduction * 100,
            params.trigger_step,
            params.restore_step,
        )

    def before_step(
        self,
        env: "MMARLMultiWalkerEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """在固定步数窗口触发与恢复故障。"""
        params = self.params
        assert isinstance(params, FixedWindowOutageParams)

        root_env = env.root_env
        current_step = ctx.get("step", 0)
        if root_env is None:
            return

        if self._active_schedule:
            self._process_schedule(root_env, current_step)
            return

        if not self._current_walker_indices:
            return

        if current_step == params.trigger_step:
            for walker_idx in self._current_walker_indices:
                self._apply_outage(root_env, walker_idx, params.outage_reduction)
            self._is_disturbed = True
            logger.info(
                "[FixedWindowOutage] Step %d: apply walkers=%s reduction=%.0f%%",
                current_step,
                self._current_walker_indices,
                params.outage_reduction * 100,
            )
        elif current_step == params.restore_step and self._is_disturbed:
            for walker_idx in self._current_walker_indices:
                self._restore_outage(root_env, walker_idx)
            self._is_disturbed = False
            logger.info(
                "[FixedWindowOutage] Step %d: restore walkers=%s",
                current_step,
                self._current_walker_indices,
            )

    def _process_schedule(self, root_env: Any, current_step: int) -> None:
        for idx, entry in enumerate(self._active_schedule):
            if current_step == entry.trigger_step and not self._schedule_applied[idx]:
                self._apply_outage(root_env, entry.walker_idx, entry.outage_reduction)
                self._schedule_applied[idx] = True
                logger.info(
                    "[FixedWindowOutage] Step %d: apply walker=%d reduction=%.0f%%",
                    current_step,
                    entry.walker_idx,
                    entry.outage_reduction * 100,
                )
            elif current_step == entry.restore_step and self._schedule_applied[idx]:
                self._restore_outage(root_env, entry.walker_idx)
                self._schedule_applied[idx] = False
                logger.info(
                    "[FixedWindowOutage] Step %d: restore walker=%d",
                    current_step,
                    entry.walker_idx,
                )

    def _apply_outage(
        self, root_env: Any, walker_idx: int, outage_reduction: float
    ) -> None:
        from .mw_continuous_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.outage_status[walker_idx] = True
            root_env.outage_reduction[walker_idx] = outage_reduction

    def _restore_outage(self, root_env: Any, walker_idx: int) -> None:
        from .mw_continuous_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.outage_status[walker_idx] = False
            root_env.outage_reduction[walker_idx] = 0.0


__all__ = [
    "FixedWindowOutageEntry",
    "FixedWindowOutagePlaybook",
    "FixedWindowOutageParams",
]
