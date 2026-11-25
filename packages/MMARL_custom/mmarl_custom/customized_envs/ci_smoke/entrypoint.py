"""CI 冒烟 Entrypoint"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint


class CiSmokeTrainEntrypoint(BaseTrainEntrypoint):
    """训练入口"""


class CiSmokeEvalEntrypoint(BaseEvalEntrypoint):
    """评估入口"""


class CiSmokeRenderEntrypoint(BaseRenderEntrypoint):
    """渲染入口"""
