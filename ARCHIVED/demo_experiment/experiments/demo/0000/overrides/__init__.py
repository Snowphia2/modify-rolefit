"""
Override 配置

在此文件中定义哪些 override 被启用。
"""

import sys
import importlib.util
from pathlib import Path

from mmarl.framework.core.override import OverrideConfig
from mmarl.framework.envs.multiwalker.mmarl.events import SpeedChangeEvent
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

# 导入自定义类 - 使用动态导入以支持 override 加载机制
_overrides_dir = Path(__file__).parent
_custom_events_spec = importlib.util.spec_from_file_location(
    "overrides_custom_events", _overrides_dir / "custom_events.py"
)
if _custom_events_spec and _custom_events_spec.loader:
    _custom_events_module = importlib.util.module_from_spec(_custom_events_spec)
    sys.modules["overrides_custom_events"] = _custom_events_module
    _custom_events_spec.loader.exec_module(_custom_events_module)
    MySpeedChangeEvent = _custom_events_module.MySpeedChangeEvent
else:
    raise ImportError("无法加载 custom_events 模块")

# from .custom_env_interface import MyMultiWalkerEnvInterface  # 取消注释以启用


class ExperimentOverrideConfig(OverrideConfig):
    """
    实验 Override 配置

    在此类的 configure() 方法中，通过 register() 显式启用 override。
    """

    def configure(self) -> None:
        """
        配置方法：启用需要的 override

        示例：启用自定义的 SpeedChangeEvent
        """
        # 启用自定义的 SpeedChangeEvent
        self.register(SpeedChangeEvent, MySpeedChangeEvent)

        # 启用自定义的环境接口（取消注释以启用）
        # self.register(MultiWalkerEnvInterface, MyMultiWalkerEnvInterface)

        # 如果需要启用其他 override，可以继续添加：
        # self.register(FrictionChangeEvent, MyFrictionChangeEvent)
        # self.register(SomePlaybook, MyPlaybook)
