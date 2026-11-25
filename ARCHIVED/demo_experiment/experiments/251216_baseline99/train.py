"""
扰动观测实验 - 训练入口

使用方式：
    uv run -m sources.demo_experiment.experiments.disturb_with_obs.train
    uv run -m sources.demo_experiment.experiments.disturb_with_obs.train --exp-name my_train
"""

from mmarl.framework.core.train_entrypoint import BaseTrainEntrypoint
from .config_class.exp_config import train_experiment
from .overrides import DisturbWithObsOverrideConfig


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    扰动观测实验训练入口

    继承 BaseTrainEntrypoint，提供标准的训练流程。
    启用 Override 配置，注入自定义环境类。
    """

    def __init__(self):
        """初始化训练入口"""
        # 启用 Override 配置
        override_cfg = DisturbWithObsOverrideConfig()
        override_cfg.configure()

        super().__init__(train_experiment)


if __name__ == "__main__":
    # ============================================================
    # 标准 CLI 入口：训练模式
    # ============================================================
    TrainEntrypoint.cli_entrypoint()
