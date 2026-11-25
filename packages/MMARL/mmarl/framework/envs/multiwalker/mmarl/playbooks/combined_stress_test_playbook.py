"""
组合压力测试 Playbook

包含多个事件：速度变化、摩擦变化、walker 瘫痪。
"""

from typing import cast
from dataclasses import dataclass

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.events import (
    SpeedChangeParams,
    FrictionChangeParams,
    WalkerParalyzeParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)


@dataclass
class CombinedStressTestParams(BasePlaybookParams):
    """组合压力测试 Playbook 参数"""

    speed_trigger: int = 50
    new_target_v: float = 0.5
    friction_trigger: int = 150
    new_friction: float = 5.0
    paralyze_trigger: int = 200
    walker_idx: int = 0


class CombinedStressTestPlaybook(MultiWalkerBasePlaybook):
    """
    组合压力测试 Playbook

    包含多个事件：速度变化、摩擦变化、walker 瘫痪。
    """

    def get_events(self) -> list[EventSpec]:
        """
        获取该 playbook 包含的 events 列表

        :return: EventSpec 列表
        """
        p = cast(CombinedStressTestParams, self.params)
        return [
            EventSpec(
                name="speed_change",
                impl_id="multiwalker.speed_change",
                params=SpeedChangeParams(
                    trigger_step=p.speed_trigger,
                    new_target_v=p.new_target_v,
                ),
            ),
            EventSpec(
                name="friction_change",
                impl_id="multiwalker.friction_change",
                params=FrictionChangeParams(
                    trigger_step=p.friction_trigger,
                    new_friction=p.new_friction,
                ),
            ),
            EventSpec(
                name="walker_paralyze",
                impl_id="multiwalker.walker_paralyze",
                params=WalkerParalyzeParams(
                    trigger_step=p.paralyze_trigger,
                    walker_idx=p.walker_idx,
                ),
            ),
        ]
