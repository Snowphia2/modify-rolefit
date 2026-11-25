"""旧运行类导入兼容入口；新入口使用强类型设置和独立组件。"""

from pathlib import Path
from typing import Any
from mmarl_custom.customized_envs.sumo_ingolstadt21.compensation import create_compensation
from mmarl_custom.envs.sumo.compensation import CompensationSettings


def CompensationRuntime(env: Any, output: Path, settings: CompensationSettings):
    return create_compensation(env, output, settings)
