"""
gamma999 标准训练实验入口点

继承 BaseEntrypoint，提供标准的实验入口逻辑。
"""

from mmarl.framework.core.entrypoint_base import BaseEntrypoint
from .config_class.exp_config import experiment


class Entrypoint(BaseEntrypoint):
    """
    gamma999 标准训练实验入口点

    使用 BaseEntrypoint 的标准逻辑，无需额外实现。
    """

    def __init__(self):
        """初始化入口点"""
        super().__init__(experiment)


if __name__ == "__main__":
    # ============================================================
    # 标准 CLI 入口：所有实验通用
    # ============================================================
    # 自动推断 exp_name = "gamma999"（从目录名）
    # 支持 --mode 和 --exp-name 参数
    Entrypoint.cli_entrypoint()
