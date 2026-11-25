"""历史Override配置兼容入口；接口现在由每个环境配置选择，不污染全局注册表。"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig


class IngolstadtOverrideConfig(OverrideConfig):
    def configure(self) -> None:
        """保留旧入口；IngolstadtEnvConfig.get_interface_class负责实例级选择。"""
