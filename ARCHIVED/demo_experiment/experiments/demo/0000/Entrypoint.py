"""
实验入口点模板

每个 Experiment 目录下的 Entrypoint.py 只需要定义一个极薄的子类，
继承自 BaseEntrypoint，并导入对应的 ExperimentConfig 实例。

使用示例：
    uv run python Entrypoint.py --mode train
    uv run python Entrypoint.py --mode eval
    uv run python Entrypoint.py --mode render
"""

import argparse
from mmarl.framework.core.entrypoint_base import BaseEntrypoint

# 从 configClass 导入实验配置
from .config_class.exp_config import experiment


class ExperimentEntrypoint(BaseEntrypoint):
    """
    实验入口点子类

    只需要继承 BaseEntrypoint 并传入 experiment 配置即可。
    如需扩展特殊行为（如自定义命令行参数解析），可以覆写父类方法。
    """

    def __init__(self):
        super().__init__(experiment=experiment)


def main():
    """主函数：解析命令行参数并运行实验"""
    parser = argparse.ArgumentParser(description="运行实验")
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "eval", "render"],
        help="运行模式：train/eval/render",
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        default="demo_0000",
        help="实验名称",
    )
    args = parser.parse_args()

    # 创建 Entrypoint 实例并运行
    ep = ExperimentEntrypoint()
    ep.run(mode=args.mode, exp_name=args.exp_name)


if __name__ == "__main__":
    main()
