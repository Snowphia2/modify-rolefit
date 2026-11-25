"""
吸引域测试实验 - 训练入口

使用方式：
    uv run -m sources.demo_experiment.experiments.basin_of_attraction.train
    uv run -m sources.demo_experiment.experiments.basin_of_attraction.train --exp-name my_train
"""

from mmarl.framework.core.train_entrypoint import BaseTrainEntrypoint
from .config_class.exp_config import train_experiment


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    吸引域测试训练入口

    继承 BaseTrainEntrypoint，提供标准的训练流程。
    """

    def __init__(self):
        """初始化训练入口"""
        super().__init__(train_experiment)


if __name__ == "__main__":
    # ============================================================
    # 标准 CLI 入口：训练模式
    # ============================================================
    TrainEntrypoint.cli_entrypoint()
