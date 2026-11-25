"""
吸引域测试实验 - 评估入口

使用方式：
    # 基础用法（使用配置文件中的 checkpoint）
    uv run -m sources.demo_experiment.experiments.basin_of_attraction.eval

    # 命令行覆盖 checkpoint
    uv run -m sources.demo_experiment.experiments.basin_of_attraction.eval --checkpoint /path/to/models
    uv run -m sources.demo_experiment.experiments.basin_of_attraction.eval --from-experiment sweep_250723_mappo --seed 1

    # 指定实验名
    uv run -m sources.demo_experiment.experiments.basin_of_attraction.eval --exp-name my_eval
"""

from mmarl.framework.core.eval_entrypoint import BaseEvalEntrypoint
from .config_class.exp_config import eval_experiment, checkpoint_cfg


class EvalEntrypoint(BaseEvalEntrypoint):
    """
    吸引域测试评估入口

    继承 BaseEvalEntrypoint，提供标准的评估流程：
    - 自动加载 checkpoint（从 checkpoint_cfg 配置）
    - 支持命令行覆盖 checkpoint 路径
    - 自动收集和上报 metrics
    """

    def __init__(self):
        """初始化评估入口"""
        super().__init__(eval_experiment, checkpoint_cfg)


if __name__ == "__main__":
    # ============================================================
    # 标准 CLI 入口：评估模式
    # ============================================================
    # 支持命令行参数：
    # --checkpoint: 显式指定 checkpoint 路径
    # --from-experiment: 从训练实验名查找
    # --seed: 指定 seed（配合 --from-experiment）
    # --exp-name: 实验名称
    EvalEntrypoint.cli_entrypoint()
