"""
斜坡地形网格 Playbook：评估用

30 个 rank 对应 30 个斜坡角度（0.5°-15°，每 rank 增加 0.5°）
地形模式：[平地(50步) -> 上坡斜面(100步) -> 平地(剩余)]
"""

from typing import Any, TYPE_CHECKING
from dataclasses import dataclass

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
class SlopeTerrainGridParams(BasePlaybookParams):
    """斜坡地形网格参数"""

    num_ranks: int = 30
    angle_start: float = 2  # 起始角度
    angle_step: float = 0.5  # 每 rank 增加角度
    flat_before_length: int = 30
    slope_length: int = 100


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class SlopeTerrainGridPlaybook(MultiWalkerBasePlaybook):
    """
    斜坡地形网格 Playbook

    在 reset 时根据 rank 设置 terrain_config。
    """

    def __init__(self, name: str, params: SlopeTerrainGridParams | None = None) -> None:
        if params is None:
            params = SlopeTerrainGridParams()
        super().__init__(name, params=params)

    def get_events(self) -> list["EventSpec"]:
        return []

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时设置 terrain_config"""
        rank = ctx.get("env_rank", 0)
        episode_count = ctx.get("episode_count", 1)
        params = self.params
        assert isinstance(params, SlopeTerrainGridParams)

        root_env = env.root_env
        if root_env is None:
            return

        # 计算角度：rank 0 = 0.5°, rank 29 = 15°
        angle = params.angle_start + rank * params.angle_step

        # 设置地形配置
        root_env.terrain_config = [
            {"type": "flat", "length": params.flat_before_length},
            {"type": "up", "length": params.slope_length, "angle": angle},
            {"type": "flat", "length": 400},
        ]

        logger.info(
            "[SlopeTerrainGrid] Episode %d, Rank %d: 角度=%.1f°",
            episode_count,
            rank,
            angle,
        )

    def before_step(
        self,
        env: "MMARLMultiWalkerEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        pass


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "SlopeTerrainGridPlaybook",
    "SlopeTerrainGridParams",
]
