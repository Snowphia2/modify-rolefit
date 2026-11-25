"""
斜坡角度课程学习 Playbook：训练用

基于 ContinuousCurriculumPlaybook，但控制斜坡角度而非重量：
- 在 on_reset 时根据全局步数选择阶段
- 从 [angle_min, angle_max] 均匀随机采样角度
- 设置 terrain_config 生成对应斜坡地形

课程学习阶段：
- 阶段 0 (0-20M)：基础训练（平地，无斜坡）
- 阶段 1 (20M-22M)：小角度（0°-5°）- 2M 步
- 阶段 2 (22M-26M)：中角度（5°-10°）- 4M 步
- 阶段 3 (26M-30M)：大角度（10°-15°）- 4M 步
"""

import random
from typing import Any, TYPE_CHECKING, cast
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
class SlopeStageParams:
    """单个课程学习阶段的参数"""

    start_step: int  # 阶段开始步数（全局步数）
    end_step: int  # 阶段结束步数（全局步数）
    angle_min: float = 0.0  # 最小角度（度）
    angle_max: float = 5.0  # 最大角度（度）


@dataclass
class SlopeCurriculumParams(BasePlaybookParams):
    """
    斜坡角度课程学习 Playbook 参数

    :param stages: 课程学习阶段列表
    :param flat_before_length: 平地段长度（步）
    :param slope_length: 斜坡段长度（步）
    """

    stages: list[SlopeStageParams] = field(default_factory=list)
    flat_before_length: int = 50  # 平地段长度
    slope_length: int = 100  # 斜坡段长度


# ════════════════════════════════════════════════════════════════
# Playbook 实现
# ════════════════════════════════════════════════════════════════


class SlopeCurriculumPlaybook(MultiWalkerBasePlaybook):
    """
    斜坡角度课程学习 Playbook：训练用

    在 on_reset 时根据全局步数选择阶段，从 [angle_min, angle_max] 均匀随机采样角度，
    设置 terrain_config 生成对应斜坡地形。
    """

    def __init__(
        self, name: str, params: SlopeCurriculumParams | None = None
    ) -> None:
        if params is None:
            params = SlopeCurriculumParams()
        super().__init__(name, params=params)

    def get_events(self) -> list["EventSpec"]:
        """课程学习 playbook 不包含预定义的 events"""
        return []

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """在 reset 时根据全局步数选择阶段并设置地形配置"""
        global_step = ctx.get("estimated_global_step", 0)
        p = cast(SlopeCurriculumParams, self.params)

        if not hasattr(env, "root_env") or env.root_env is None:
            return

        root_env = env.root_env

        # ════════════════════════════════════════════════════════════════
        # 查找当前课程阶段
        # ════════════════════════════════════════════════════════════════
        current_stage = self._find_stage(global_step, p.stages)

        if current_stage is None:
            # 阶段 0：基础训练（平地，无斜坡）
            root_env.terrain_config = None  # 使用默认地形
            logger.debug(
                "[SlopeCurriculum] 全局步数 %d: 基础训练阶段（平地）",
                global_step,
            )
            return

        # ════════════════════════════════════════════════════════════════
        # 从 [angle_min, angle_max] 均匀随机采样角度
        # ════════════════════════════════════════════════════════════════
        angle = random.uniform(current_stage.angle_min, current_stage.angle_max)

        # ════════════════════════════════════════════════════════════════
        # 设置地形配置：[平地 → 上坡 → 平地]
        # ════════════════════════════════════════════════════════════════
        root_env.terrain_config = [
            {"type": "flat", "length": p.flat_before_length},
            {"type": "up", "length": p.slope_length, "angle": angle},
            {"type": "flat", "length": 400},  # 剩余平地
        ]

        logger.info(
            "[SlopeCurriculum] 全局步数 %d, Episode %d: 角度=%.1f° "
            "(阶段: %.1f°-%.1f°)",
            global_step,
            ctx.get("episode_count", 1),
            angle,
            current_stage.angle_min,
            current_stage.angle_max,
        )

    def _find_stage(
        self,
        global_step: int,
        stages: list[SlopeStageParams],
    ) -> SlopeStageParams | None:
        """查找当前阶段"""
        for stage in stages:
            if stage.start_step <= global_step < stage.end_step:
                return stage
        return None


# ════════════════════════════════════════════════════════════════
# 导出
# ════════════════════════════════════════════════════════════════

__all__ = [
    "SlopeCurriculumPlaybook",
    "SlopeCurriculumParams",
    "SlopeStageParams",
]
