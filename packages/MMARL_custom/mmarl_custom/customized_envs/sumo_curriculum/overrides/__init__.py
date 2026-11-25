"""
SUMO Curriculum Override 配置

复用 sumo_transient 的 Override 配置。
"""

from mmarl_custom.customized_envs.sumo_transient.overrides import (
    SumoTransientOverrideConfig,
)

__all__ = ["SumoTransientOverrideConfig"]
