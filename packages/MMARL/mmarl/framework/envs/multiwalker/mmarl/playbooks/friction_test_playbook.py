"""
摩擦测试 Playbook

在指定步数时改变地面摩擦系数。
"""

from typing import cast
from dataclasses import dataclass

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.events import (
    FrictionChangeParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)


@dataclass
class FrictionTestParams(BasePlaybookParams):
    """摩擦测试 Playbook 参数"""
    trigger_step: int = 100
    new_friction: float = 5.0


class FrictionTestPlaybook(MultiWalkerBasePlaybook):
    """
    摩擦测试 Playbook

    在指定步数时改变地面摩擦系数。
    """

    def get_events(self) -> list[EventSpec]:
        """
        获取该 playbook 包含的 events 列表

        :return: EventSpec 列表
        """
        p = cast(FrictionTestParams, self.params)
        return [
            EventSpec(
                name="friction_change",
                impl_id="multiwalker.friction_change",
                params=FrictionChangeParams(
                    trigger_step=p.trigger_step,
                    new_friction=p.new_friction,
                ),
            ),
        ]


