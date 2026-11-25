"""
动态布局场景 Playbook

动态布局：测试智能体在不同地图的泛化能力。
"""

from dataclasses import dataclass, field
from typing import cast

from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams

from .base_playbook import OvercookedBasePlaybook
from mmarl.framework.envs.overcooked.mmarl.events import (
    LayoutChangeParams,
)


@dataclass
class DynamicLayoutParams(BasePlaybookParams):
    """
    动态布局参数配置
    
    :param layouts: 要切换的地图列表
    :param switch_interval: 切换间隔（步数）
    """
    layouts: list[str] = field(
        default_factory=lambda: [
            "cramped_room",
            "asymmetric_advantages",
            "coordination_ring",
        ]
    )
    switch_interval: int = 200  # 每 200 步切换地图


class DynamicLayoutPlaybook(OvercookedBasePlaybook):
    """
    动态布局场景 Playbook
    
    动态布局：测试智能体在不同地图的泛化能力。
    通过在不同步数切换地图布局来测试智能体的适应性。
    """
    
    def get_events(self) -> list[EventSpec]:
        """
        获取该 playbook 包含的 events 列表
        
        :return: EventSpec 列表
        """
        p = cast(DynamicLayoutParams, self.params)
        if p is None:
            p = DynamicLayoutParams()
        
        events = []
        # 第一个地图在 reset 时已经设置，从第二个开始切换
        layouts = p.layouts
        switch_interval = p.switch_interval
        for i, layout in enumerate(layouts[1:], 1):
            events.append(
                EventSpec(
                    name=f"layout_change_{i}",
                    impl_id="overcooked.layout_change",
                    params=LayoutChangeParams(
                        trigger_step=i * switch_interval,
                        new_layout=layout,
                    ),
                )
            )
        return events
    
    def apply_config_override(self, env_cfg):
        """
        应用配置覆写：设置初始地图
        
        :param env_cfg: 原始环境配置
        :return: 覆写后的环境配置
        """
        p = cast(DynamicLayoutParams, self.params)
        if p is not None and p.layouts:
            # 设置初始地图为第一个地图
            env_cfg.layout_name = p.layouts[0]
        return env_cfg

