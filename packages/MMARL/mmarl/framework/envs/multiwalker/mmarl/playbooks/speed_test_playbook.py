"""
速度测试 Playbook

在指定步数时改变目标速度（适用于 move scenario）。
"""

from typing import cast
from dataclasses import dataclass

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.events import (
    SpeedChangeParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)


@dataclass
class SpeedTestParams(BasePlaybookParams):
    """速度测试 Playbook 参数"""
    trigger_step: int = 100
    new_target_v: float = 0.5


class SpeedTestPlaybook(MultiWalkerBasePlaybook):
    """
    速度测试 Playbook

    在指定步数时改变目标速度（适用于 move scenario）。
    """

    def get_events(self) -> list[EventSpec]:
        """
        获取该 playbook 包含的 events 列表

        :return: EventSpec 列表
        """
        p = cast(SpeedTestParams, self.params)
        return [
            EventSpec(
                name="speed_change",
                impl_id="multiwalker.speed_change",
                params=SpeedChangeParams(
                    trigger_step=p.trigger_step,
                    new_target_v=p.new_target_v,
                ),
            ),
        ]


