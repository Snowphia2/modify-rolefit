"""
吸引域测试 Playbook

根据 rank 自动切换测试参数（角度和坡长），用于评估 policy 在不同参数组合下的成功率。
"""

from typing import Any, TYPE_CHECKING, cast
from dataclasses import dataclass, field

from mmarl.framework.core.env.playbooks import BasePlaybookParams
from mmarl.framework.core.env.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)

# 从实验目录导入 ParameterGrid
from .parameter_grid import ParameterGrid, ParameterGridConfig

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


@dataclass
class BasinOfAttractionParams(BasePlaybookParams):
    """
    吸引域测试 Playbook 参数

    :param angles: 角度列表（度），默认 1-49 度，步长 2
    :param slope_lengths: 坡长列表（步数），默认 [5, 7, 10]
    :param flat_before: 上坡前平地长度（步数）
    :param flat_after: 上坡后平地长度（步数）
    """

    angles: list[int] = field(default_factory=lambda: list(range(1, 51, 2)))
    slope_lengths: list[int] = field(default_factory=lambda: [5, 7, 10])
    flat_before: int = 50
    flat_after: int = 100


class BasinOfAttractionPlaybook(MultiWalkerBasePlaybook):
    """
    吸引域测试剧本：根据 rank 自动切换测试参数

    在 reset 时根据 env_rank 动态设置地形配置，实现参数扫描。
    每个 rank 对应一个参数组合（角度 × 坡长）。
    """

    def __init__(self, name: str, params: BasinOfAttractionParams | None = None):
        """
        初始化吸引域测试 playbook

        :param name: playbook 名称
        :param params: Playbook 参数配置（dataclass 实例）
        """
        if params is None:
            params = BasinOfAttractionParams()
        super().__init__(name, params=params)

        # 构建参数网格
        p = cast(BasinOfAttractionParams, self.params)
        self._grid = ParameterGrid(
            ParameterGridConfig(
                angles=p.angles,
                slope_lengths=p.slope_lengths,
            )
        )

    def get_events(self) -> list["EventSpec"]:
        """
        获取该 playbook 包含的 events 列表

        吸引域测试 playbook 不包含 events，只通过配置覆写和 on_reset 实现。

        :return: EventSpec 列表（空列表）
        """
        return []

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """
        在 reset 时根据 rank 动态设置地形参数

        关键：此方法在 EnhancedMMARLEnv.reset() 中被调用，
              在底层 super().reset() **之前** 执行。
              因此可以修改 env.root_env.terrain_config，然后底层 reset 会使用新配置生成地形。

        :param env: MultiWalker 环境实例
        :param ctx: 上下文信息，包含 env_rank
        """
        rank = ctx.get("env_rank", 0)
        print(f"set terrain_config rank {rank}")
        angle, length = self._grid.get_params_by_rank(rank)

        # 获取参数
        p = cast(BasinOfAttractionParams, self.params)

        # 动态修改底层环境的地形配置
        # 注意：需要在底层 reset 之前设置，这样 reset 时会使用新配置
        if env.root_env is not None:
            env.root_env.terrain_config = [
                {"type": "flat", "length": p.flat_before},
                {"type": "up", "length": length, "angle": angle},
                {"type": "flat", "length": p.flat_after},
            ]
            print(f"set terrain_config rank {rank}: {env.root_env.terrain_config}")

        # 存储到 ctx，供 Metric 使用
        ctx["current_angle"] = angle
        ctx["current_slope_length"] = length

        # 也可以在 env.root_env 上设置，供后续访问（如果支持）
        if env.root_env is not None and hasattr(env.root_env, "_current_test_angle"):
            env.root_env._current_test_angle = angle  # type: ignore[attr-defined]
            env.root_env._current_test_slope_length = length  # type: ignore[attr-defined]
