"""
压力测试场景 Playbook

压力测试：加快游戏节奏，测试协作效率。
"""

from dataclasses import dataclass
from typing import cast

from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams

from .base_playbook import OvercookedBasePlaybook
from mmarl.framework.envs.overcooked.mmarl.events import (
    IngredientSpeedParams,
)


@dataclass
class PressureTestParams(BasePlaybookParams):
    """
    压力测试参数配置
    
    :param speed_multiplier: 游戏速度倍数（1.5 = 游戏速度加快 50%）
    """
    speed_multiplier: float = 1.5


class PressureTestPlaybook(OvercookedBasePlaybook):
    """
    压力测试场景 Playbook
    
    压力测试：加快游戏节奏，测试协作效率。
    通过缩短 horizon 和加快食材补充速度来增加压力。
    """
    
    def get_events(self) -> list[EventSpec]:
        """
        获取该 playbook 包含的 events 列表
        
        :return: EventSpec 列表
        """
        p = cast(PressureTestParams, self.params)
        if p is None:
            p = PressureTestParams()
        
        return [
            EventSpec(
                name="ingredient_speed_boost",
                impl_id="overcooked.ingredient_speed",
                params=IngredientSpeedParams(
                    trigger_step=100,
                    respawn_time_multiplier=p.speed_multiplier,
                ),
            ),
        ]
    
    def apply_config_override(self, env_cfg):
        """
        应用配置覆写：缩短 horizon，增加压力
        
        :param env_cfg: 原始环境配置
        :return: 覆写后的环境配置
        """
        # 缩短 horizon，增加压力
        env_cfg.horizon = 300
        env_cfg.max_cycles = 300
        return env_cfg

