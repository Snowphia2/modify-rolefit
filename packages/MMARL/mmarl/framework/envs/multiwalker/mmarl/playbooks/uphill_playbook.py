"""
上坡 Playbook 示例

演示如何使用配置覆写和自定义流程方法。
"""

from typing import Any, TYPE_CHECKING, cast
from dataclasses import dataclass

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.config import (
        MultiWalkerEnvConfig,
    )
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


@dataclass
class UphillParams(BasePlaybookParams):
    """上坡 Playbook 参数"""
    angle: float = 10.0
    length: int = 50


class UphillPlaybook(MultiWalkerBasePlaybook):
    """
    上坡 Playbook

    通过配置覆写修改地形配置，创建上坡场景。
    演示如何使用自定义流程方法。
    """

    def __init__(self, name: str, params: UphillParams | None = None):
        """
        初始化上坡 playbook

        :param name: playbook 名称
        :param params: Playbook 参数配置（dataclass 实例）
        """
        if params is None:
            params = UphillParams()
        super().__init__(name, params=params)

    @property
    def angle(self) -> float:
        """上坡角度（度）"""
        p = cast(UphillParams, self.params)
        return p.angle

    @property
    def length(self) -> int:
        """上坡长度（步数）"""
        p = cast(UphillParams, self.params)
        return p.length

    def get_events(self) -> list["EventSpec"]:
        """
        获取该 playbook 包含的 events 列表

        上坡 playbook 不包含 events，只通过配置覆写和自定义流程方法实现。

        :return: EventSpec 列表（空列表）
        """
        return []

    def apply_config_override(
        self, env_cfg: "MultiWalkerEnvConfig"
    ) -> "MultiWalkerEnvConfig":
        """
        应用配置覆写：修改地形配置为上坡

        :param env_cfg: MultiWalker 环境配置（类型已特化）
        :return: 覆写后的环境配置
        """

        # 创建地形配置：前段平坦 + 上坡段 + 后段平坦
        # 注意：这里需要根据实际的 MultiWalkerEnv 地形配置接口来调整
        # 暂时返回原配置，实际实现时需要修改 terrain_config
        # env_cfg.terrain_config = [
        #     {"type": "flat", "length": 50},
        #     {"type": "up", "length": self.length, "angle": self.angle},
        #     {"type": "flat", "length": 100},
        # ]

        return env_cfg

    def after_step(
        self,
        env: "MMARLMultiWalkerEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        自定义 after_step 流程：在上坡段记录额外信息

        :param env: 环境实例
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        current_step = ctx.get("step", 0)
        # 假设上坡段在 50-100 步之间
        if 50 <= current_step <= 50 + self.length:
            # 可以在 info 中添加上坡相关的信息
            for info in transition.get("infos", []):
                if isinstance(info, dict):
                    info["is_uphill"] = True
                    info["uphill_progress"] = (current_step - 50) / self.length


