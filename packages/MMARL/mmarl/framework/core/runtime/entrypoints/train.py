"""
BaseTrainEntrypoint: 训练入口基类

设计原则：
- 单一职责：只负责训练流程
- 消除特殊情况：不需要 if mode == "train" 判断
- 类型安全：使用 ExperimentConfig（不区分 train/eval）
"""

import argparse
from typing import Any

from mmarl.framework.core.runtime.entrypoints.base import BaseEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig


class BaseTrainEntrypoint(BaseEntrypoint):
    """
    训练入口基类

    职责：
    - 读取训练配置（ExperimentConfig）
    - 构建 runner 并执行训练
    - 管理 wandb 日志
    - 支持从 checkpoint 续训（可选）

    子类只需：
    ```python
    class TrainEntrypoint(BaseTrainEntrypoint):
        def __init__(self, experiment, checkpoint=None):
            super().__init__(experiment, checkpoint)

    if __name__ == "__main__":
        TrainEntrypoint.cli_entrypoint()
    ```
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig | None = None,
    ):
        """
        初始化训练入口

        :param experiment: 实验配置对象
        :param checkpoint: Checkpoint 配置（可选，用于续训）
        """
        super().__init__(experiment)
        self.checkpoint = checkpoint

    def _build_runner(self, mode: str, exp_name: str = "default") -> Any:
        """
        构造 runner 实例（覆写基类方法，支持 checkpoint 续训）

        :param mode: 运行模式
        :param exp_name: 实验名称
        :return: Runner 实例
        """
        if self._runner is None:
            # 转换为 runner 需要的配置格式
            harl_cfg = self._to_harl_config(mode, exp_name)

            # ✨ 确保 train 配置中 model_dir 存在（HARL off-policy runner 要求）
            if "train" not in harl_cfg["algo_args"]:
                harl_cfg["algo_args"]["train"] = {}

            # 设置 model_dir：有 checkpoint 时为路径，否则为 None
            if self.checkpoint is not None:
                harl_cfg["algo_args"]["train"]["model_dir"] = self._resolve_checkpoint_path()
            else:
                harl_cfg["algo_args"]["train"]["model_dir"] = None

            # 从 algo_id 获取 runner 类
            runner_cls = self.experiment.algo_id.runner_cls

            # 通过 MMARL BaseRunner 架构包装 HARL runner
            self._runner = self.create_runner(runner_cls, harl_cfg)
        return self._runner

    def _resolve_checkpoint_path(self) -> str:
        """
        解析 checkpoint 路径

        使用 CheckpointConfig.resolve_path() 统一解析逻辑。

        :return: checkpoint 绝对路径
        :raises ValueError: 如果 checkpoint 配置不完整
        :raises FileNotFoundError: 如果 checkpoint 不存在
        """
        if self.checkpoint is None:
            raise ValueError("checkpoint 为 None，无法解析路径")

        try:
            # 获取当前实验目录（用于 resolve_path）
            current_experiment_dir = self._setup_results_dir().parent
            checkpoint_path = self.checkpoint.resolve_path(current_experiment_dir)

            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint 不存在: {checkpoint_path}")

            return str(checkpoint_path.resolve())
        except ValueError as e:
            raise ValueError(
                f"Checkpoint 配置错误: {e}\n"
                "必须指定 checkpoint 路径（path / from_experiment / relative_path）"
            )

    def run(self, exp_name: str | None = None, mnemonic: str | None = None) -> None:
        """
        训练流程

        :param exp_name: 实验名称（None 时自动推断）
        :param mnemonic: 助记词（强制要求，如果未提供则交互式输入）
        """
        # 自动推断 exp_name
        if exp_name is None:
            exp_name = self.get_default_exp_name()

        # 验证并获取助记词（训练模式强制要求）
        if mnemonic is None:
            mnemonic = input("请输入助记词（mnemonic）以标识本次训练: ").strip()
            if not mnemonic:
                raise ValueError("训练模式必须提供助记词")

        # 保存 mnemonic
        self._mnemonic = mnemonic

        # 1. 设置 results 目录
        results_dir = self._setup_results_dir()

        # ✨ 2. 预先初始化 wandb（在创建 Runner 之前）
        # 这样 wandb.tensorboard.patch 会在 SummaryWriter 创建之前被调用
        if self.experiment.wandb is not None and self.experiment.wandb.enabled:
            self._init_wandb_before_runner("train", exp_name, results_dir, mnemonic)

        # 3. 构造 runner（训练模式）
        self._build_runner("train", exp_name)

        # 4. 初始化 wandb（如果尚未初始化）
        if not self._wandb_initialized:
            self._init_wandb(exp_name, job_type="train", mnemonic=mnemonic)

        # 5. 运行训练
        if self._runner is None:
            raise RuntimeError("Runner 未初始化")
        self._runner.run()

        # 6. 关闭 wandb
        self._finish_wandb()

    @classmethod
    def cli_entrypoint(cls, **kwargs: Any) -> None:
        """
        标准 CLI 入口点：解析命令行参数并运行训练

        用法：
        ```python
        if __name__ == "__main__":
            TrainEntrypoint.cli_entrypoint()
        ```

        高级用法（覆写参数）：
        ```python
        if __name__ == "__main__":
            TrainEntrypoint.cli_entrypoint(
                experiment_override=custom_experiment,
            )
        ```

        :param kwargs: 可选参数
            - experiment_override: 覆盖实验配置
        """
        # 创建命令行参数解析器
        parser = argparse.ArgumentParser(description="运行训练实验")
        parser.add_argument(
            "--exp-name",
            type=str,
            default=None,
            help="实验名称（默认自动推断）",
        )
        parser.add_argument(
            "--mnemonic",
            type=str,
            default=None,
            help="助记词（强制要求，用于标识本次训练，如果未提供则交互式输入）",
        )

        # 解析参数
        args = parser.parse_args()

        # 实例化 Entrypoint
        experiment_override = kwargs.get("experiment_override", None)
        if experiment_override is not None:
            instance = cls(experiment_override)
        else:
            instance = cls()  # type: ignore[call-arg]

        # 运行训练（mnemonic 如果未提供，会在 run() 方法中交互式输入）
        instance.run(exp_name=args.exp_name, mnemonic=args.mnemonic)
