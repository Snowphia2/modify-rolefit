"""
标准场景 Playbook

标准场景：无事件，使用默认配置。
"""

from mmarl.framework.core.env.plugins.core.events import EventSpec

from .base_playbook import OvercookedBasePlaybook


class StandardPlaybook(OvercookedBasePlaybook):
    """
    标准场景 Playbook
    
    标准场景：无事件，使用默认配置。
    用于基准测试和对比实验。
    """
    
    def get_events(self) -> list[EventSpec]:
        """
        获取该 playbook 包含的 events 列表
        
        :return: 空列表（无事件）
        """
        return []  # 无事件
    
    def apply_config_override(self, env_cfg):
        """
        应用配置覆写
        
        :param env_cfg: 原始环境配置
        :return: 原始配置（不修改）
        """
        # 使用标准配置，不修改
        return env_cfg




