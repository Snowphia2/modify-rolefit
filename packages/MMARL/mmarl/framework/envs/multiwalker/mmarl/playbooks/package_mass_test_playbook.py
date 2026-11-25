"""
包裹质量测试 Playbook

在指定步数时改变包裹质量。
"""

from typing import cast
from dataclasses import dataclass

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.events import (
    PackageMassChangeParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)


@dataclass
class PackageMassTestParams(BasePlaybookParams):
    """包裹质量测试 Playbook 参数"""
    trigger_step: int = 100
    new_mass: float = 20.0


class PackageMassTestPlaybook(MultiWalkerBasePlaybook):
    """
    包裹质量测试 Playbook

    在指定步数时改变包裹质量。
    """

    def get_events(self) -> list[EventSpec]:
        """
        获取该 playbook 包含的 events 列表

        :return: EventSpec 列表
        """
        p = cast(PackageMassTestParams, self.params)
        return [
            EventSpec(
                name="package_mass_change",
                impl_id="multiwalker.package_mass_change",
                params=PackageMassChangeParams(
                    trigger_step=p.trigger_step,
                    new_mass=p.new_mass,
                ),
            ),
        ]


