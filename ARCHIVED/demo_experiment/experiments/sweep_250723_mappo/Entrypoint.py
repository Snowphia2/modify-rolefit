"""
sweep_250723_mappo 实验入口点

继承 BaseEntrypoint，提供标准的实验入口逻辑。
https://wandb.ai/yuzh2001-iscas/mmarl-basin-of-attraction/runs/o4x5k0ek
"""

from mmarl.framework.core.entrypoint_base import BaseEntrypoint
from .config_class.exp_config import experiment


class Entrypoint(BaseEntrypoint):
    """
    sweep_250723_mappo 实验入口点

    使用 BaseEntrypoint 的标准逻辑，无需额外实现。
    """

    def __init__(self):
        """初始化入口点"""
        super().__init__(experiment)


if __name__ == "__main__":
    # ============================================================
    # 标准 CLI 入口：所有实验通用
    # ============================================================
    # 支持 --mode 和 --exp-name 参数
    Entrypoint.cli_entrypoint()
