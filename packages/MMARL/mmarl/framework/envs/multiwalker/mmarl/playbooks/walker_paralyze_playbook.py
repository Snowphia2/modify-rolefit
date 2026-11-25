"""
Walker 瘫痪测试 Playbook

在指定步数时使某个 walker 瘫痪（停止动作）。
"""

from typing import cast
from dataclasses import dataclass

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.events import (
    WalkerParalyzeParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)


@dataclass
class WalkerParalyzeTestParams(BasePlaybookParams):
    """Walker 瘫痪测试 Playbook 参数"""
    trigger_step: int = 100
    walker_idx: int = 0


class WalkerParalyzePlaybook(MultiWalkerBasePlaybook):
    """
    Walker 瘫痪测试 Playbook

    在指定步数时使某个 walker 瘫痪（停止动作）。
    """

    def get_events(self) -> list[EventSpec]:
        """
        获取该 playbook 包含的 events 列表

        :return: EventSpec 列表
        """
        p = cast(WalkerParalyzeTestParams, self.params)
        return [
            EventSpec(
                name="walker_paralyze",
                impl_id="multiwalker.walker_paralyze",
                params=WalkerParalyzeParams(
                    trigger_step=p.trigger_step,
                    walker_idx=p.walker_idx,
                ),
            ),
        ]


