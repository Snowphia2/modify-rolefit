"""
BaseEvalEntrypoint: 评估入口基类

设计原则：
- 单一职责：只负责评估流程
- 自动 checkpoint 查找：从实验名自动定位 checkpoint
- 自动配置同步：checkpoint 路径自动同步到 algo_args["train"]["model_dir"]
"""

import argparse
from typing import Any

import numpy as np

from mmarl.framework.core.runtime.entrypoints.base import BaseEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig
from common_logger import get_logger

logger = get_logger(__name__)


class BaseEvalEntrypoint(BaseEntrypoint):
    """
    评估入口基类

    职责：
    - 读取评估配置（ExperimentConfig）
    - 解析 checkpoint 路径（支持三种方式）
    - 构建 runner 并执行评估
    - 自动同步 checkpoint 到 HARL 配置
    - 管理 wandb 日志

    Checkpoint 指定方式（优先级从高到低）：
    1. 显式路径：checkpoint.path
    2. 自动查找：checkpoint.from_experiment
    3. 相对路径：checkpoint.relative_path

    子类只需：
    ```python
    class EvalEntrypoint(BaseEvalEntrypoint):
        def __init__(self):
            super().__init__(eval_experiment, checkpoint_config)

    if __name__ == "__main__":
        EvalEntrypoint.cli_entrypoint()
    ```
    """

    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig,
        is_eval_once: bool = False,
        is_eval_every: bool = False,
    ):
        """
        初始化评估入口

        :param experiment: 实验配置对象
        :param checkpoint: Checkpoint 配置
        :param is_eval_once: 是否为 eval_once 模式（每个 thread 只执行一个 episode）
        :param is_eval_every: 是否为 eval_every 模式（同步分轮运行，保证每个 thread 运行相同数量的 episode）
        """
        super().__init__(experiment)
        self.checkpoint = checkpoint
        self.is_eval_once = is_eval_once
        self.is_eval_every = is_eval_every

    def _resolve_checkpoint(self) -> str:
        """
        解析 checkpoint 路径

        优先级：
        1. checkpoint.path（显式路径）
        2. checkpoint.from_experiment（自动查找）
        3. checkpoint.relative_path（相对路径）

        :return: checkpoint 绝对路径
        :raises ValueError: 如果没有指定任何 checkpoint 路径
        :raises FileNotFoundError: 如果 checkpoint 不存在
        """
        # ✨ 使用 CheckpointConfig.resolve_path() 统一解析逻辑
        try:
            # 获取当前实验目录（用于 resolve_path）
            current_experiment_dir = self._setup_results_dir().parent
            checkpoint_path = self.checkpoint.resolve_path(current_experiment_dir)

            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint 不存在: {checkpoint_path}")

            return str(checkpoint_path.resolve())
        except ValueError as e:
            # 如果 resolve_path 抛出 ValueError，说明配置不完整
            raise ValueError(
                f"Checkpoint 配置错误: {e}\n"
                "必须指定 checkpoint 路径（path / from_experiment / relative_path）"
            )

    def _find_checkpoint_from_experiment(
        self,
        experiment_name: str,
        seed: int | None = None,
    ) -> str:
        """
        从实验名自动查找 checkpoint

        查找逻辑（参考 eval.py）：
        1. 构造路径：results/{env}/{task}/{algo}/{exp_name}/
        2. 查找 seed 文件夹（seed-xxxxx-yyyy-mm-dd-hh-mm-ss-mmm）
        3. 选择指定 seed 或第一个 seed
        4. 返回 models/ 目录路径

        :param experiment_name: 训练实验名称（如 "sweep_250723_mappo"）
        :param seed: 指定 seed（None 则选择第一个）
        :return: checkpoint 绝对路径
        :raises FileNotFoundError: 如果实验目录或 checkpoint 不存在
        """
        results_dir = self._setup_results_dir()
        env_name = self.experiment.env_id.harl_name
        algo_name = self.experiment.algo_id.harl_name

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 1. 获取 task 名称（环境特定）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # TODO: 这里硬编码了 "multiwalker"，未来应该从 env_cfg 获取
        if env_name == "pettingzoo_mw":
            task = "multiwalker"
        elif env_name == "pettingzoo_mw_llm":
            task = "multiwalker_llm"
        else:
            # 默认使用 env_name 作为 task
            task = env_name

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 2. 构造实验目录路径
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        experiment_dir = results_dir / env_name / task / algo_name / experiment_name

        if not experiment_dir.exists():
            raise FileNotFoundError(
                f"训练实验目录不存在: {experiment_dir}\n"
                f"请检查 from_experiment='{experiment_name}' 是否正确"
            )

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 3. 查找 seed 文件夹
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        seed_folders = [
            d
            for d in experiment_dir.iterdir()
            if d.is_dir() and d.name.startswith("seed-")
        ]

        if not seed_folders:
            raise FileNotFoundError(
                f"未找到 seed 文件夹: {experiment_dir}\n"
                f"该目录下没有以 'seed-' 开头的子目录"
            )

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 4. 选择 seed 文件夹
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if seed is not None:
            # 精确匹配指定 seed
            seed_folder = next(
                (d for d in seed_folders if f"seed-{seed:05d}" in d.name),
                None,
            )
            if seed_folder is None:
                available_seeds = [d.name for d in seed_folders]
                raise FileNotFoundError(
                    f"未找到 seed {seed}: {experiment_dir}\n"
                    f"可用的 seed: {available_seeds}"
                )
        else:
            # 默认选择第一个（按字母序排序）
            seed_folder = sorted(seed_folders)[0]
            logger.info("未指定 seed，自动选择: %s", seed_folder.name)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 5. 构造 checkpoint 路径
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        checkpoint_path = seed_folder / "models"

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint 不存在: {checkpoint_path}\n"
                f"该 seed 文件夹下没有 'models' 目录"
            )

        return str(checkpoint_path.resolve())

    def run(self, exp_name: str | None = None) -> None:
        """
        评估流程

        :param exp_name: 实验名称（None 时自动推断）
        """
        # 自动推断 exp_name
        if exp_name is None:
            exp_name = self.get_default_exp_name()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 1. 解析 checkpoint 路径
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        checkpoint_path = self._resolve_checkpoint()
        logger.info("✓ 加载 checkpoint: %s", checkpoint_path)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 2. 设置 results 目录（eval 结果）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._setup_results_dir()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 3. 构造 runner（注入 checkpoint）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._build_runner_with_checkpoint("eval", exp_name, checkpoint_path)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 4. 初始化 wandb（根据模式选择 job_type）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if self.is_eval_once:
            job_type = "eval_once"
        elif self.is_eval_every:
            job_type = "eval_every"
        else:
            job_type = "eval"
        self._init_wandb(exp_name, job_type=job_type)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 5. 运行评估（根据模式选择方法）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if self._runner is None:
            raise RuntimeError("Runner 未初始化")

        if self.is_eval_once:
            # eval_once 模式：调用 eval_once() 方法
            # OffPolicyBaseRunner 的 eval_once(step=0) 有默认参数，可以兼容两种调用方式
            self._runner.eval_once()
        elif self.is_eval_every:
            # eval_every 模式：调用 eval_every_thread_sync() 方法
            # OffPolicyBaseRunner 的 eval_every_thread_sync(step=0) 有默认参数，可以兼容两种调用方式
            self._runner.eval_every_thread_sync()
        else:
            # 普通 eval 模式
            # OffPolicyBaseRunner 的 eval(step=0) 有默认参数，可以兼容两种调用方式
            self._runner.eval()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 6. 收集 metrics 并 log 到 wandb（根据模式选择方法）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if self.is_eval_once:
            self._log_eval_metrics_first_episode_only()
        else:
            # eval_every 和普通 eval 都使用完整的 metrics 收集
            self._log_eval_metrics()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 7. 输出 metrics（JSON 文件 + rich table 打印）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        if self.is_eval_once:
            self._output_eval_metrics_first_episode_only()
        else:
            # eval_every 和普通 eval 都使用完整的 metrics 输出
            self._output_eval_metrics()

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 8. 绘制时序图并分析稳态（如果有 TimeSeries Metric）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        try:
            self._plot_time_series_and_analyze()
        except Exception as e:
            logger.warning("时序绘图和分析失败: %s", e)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 9. 关闭 wandb
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        self._finish_wandb()

    def _build_runner_with_checkpoint(
        self,
        mode: str,
        exp_name: str,
        checkpoint_path: str,
    ) -> None:
        """
        构造 runner（注入 checkpoint）

        关键设计：
        - 自动将 checkpoint_path 同步到 algo_args["train"]["model_dir"]
        - 用户无需手动设置 HARL 底层参数

        :param mode: 运行模式（"eval"）
        :param exp_name: 实验名称
        :param checkpoint_path: checkpoint 路径
        """
        # 获取 HARL 配置
        harl_cfg = self._to_harl_config(mode, exp_name)

        # ✅ 自动同步 checkpoint 到 HARL 配置
        # HARL 的 Runner 会在 __init__ 中检查 algo_args["train"]["model_dir"]
        # 如果不为 None，则调用 restore() 加载模型
        if "train" not in harl_cfg["algo_args"]:
            harl_cfg["algo_args"]["train"] = {}

        harl_cfg["algo_args"]["train"]["model_dir"] = checkpoint_path

        # 通过 MMARL BaseRunner 架构包装 HARL runner
        runner_cls = self.experiment.algo_id.runner_cls
        self._runner = self.create_runner(runner_cls, harl_cfg)

        # 如果是 eval_once 模式，设置环境标志
        if self.is_eval_once and hasattr(self._runner, "eval_envs"):
            eval_envs = self._runner.eval_envs
            if hasattr(eval_envs, "set_eval_once_mode"):
                eval_envs.set_eval_once_mode(True)

        logger.info("✓ Runner 已初始化（checkpoint 已自动加载）")

    @classmethod
    def cli_entrypoint(cls, **kwargs: Any) -> None:
        """
        标准 CLI 入口点：解析命令行参数并运行评估

        用法：
        ```python
        if __name__ == "__main__":
            EvalEntrypoint.cli_entrypoint()
        ```

        高级用法（命令行覆盖 checkpoint）：
        ```bash
        python eval.py --checkpoint /path/to/models
        python eval.py --exp-name my_eval
        ```

        :param kwargs: 可选参数
            - experiment_override: 覆盖实验配置
            - checkpoint_override: 覆盖 checkpoint 配置
        """
        # 创建命令行参数解析器
        parser = argparse.ArgumentParser(description="运行评估实验")
        parser.add_argument(
            "--exp-name",
            type=str,
            default=None,
            help="实验名称（默认自动推断）",
        )
        parser.add_argument(
            "--checkpoint",
            type=str,
            default=None,
            help="覆盖 checkpoint 路径（显式指定）",
        )
        parser.add_argument(
            "--from-experiment",
            type=str,
            default=None,
            help="从训练实验名查找 checkpoint",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=None,
            help="指定 seed（配合 --from-experiment 使用）",
        )

        # 解析参数
        args = parser.parse_args()

        # 实例化 Entrypoint
        experiment_override = kwargs.get("experiment_override", None)
        checkpoint_override = kwargs.get("checkpoint_override", None)

        if experiment_override is not None and checkpoint_override is not None:
            instance = cls(experiment_override, checkpoint_override)
        else:
            instance = cls()  # type: ignore[call-arg]

        # 命令行覆盖 checkpoint
        if args.checkpoint is not None:
            instance.checkpoint.path = args.checkpoint
        elif args.from_experiment is not None:
            instance.checkpoint.from_experiment = args.from_experiment
            if args.seed is not None:
                instance.checkpoint.seed = args.seed

        # 运行评估
        instance.run(exp_name=args.exp_name)

    def _collect_eval_metrics_first_episode_only(self) -> dict[str, float] | None:
        """
        收集 eval 环境的 metric 结果（只统计每个 thread 的第一个 episode）

        与 _collect_eval_metrics() 的区别：
        - 原方法：统计所有 episode 的 metric 数据
        - 新方法：只统计每个 thread 的第一个 episode 数据

        :return: 合并后的 metrics 字典（键为 metric 名称，值为平均值），如果无法收集则返回 None
        """
        if self._runner is None:
            return None

        # 检查是否有 eval_envs
        if not hasattr(self._runner, "eval_envs") or self._runner.eval_envs is None:
            return None

        from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase

        # 获取 n_eval_rollout_threads（每个 thread 对应一个环境）
        # 从 algo_cfg.eval 中获取（BaseAlgoConfig 有 eval 字段，类型为 EvalConfig）
        n_threads = getattr(
            getattr(self.experiment.algo_cfg, "eval", None),
            "n_eval_rollout_threads",
            1,
        )

        # 收集所有环境的 metric 结果
        all_metrics: list[dict[str, Any]] = []
        eval_envs = self._runner.eval_envs

        # 优先使用 get_metrics() 方法（支持 ShareSubprocVecEnv 的 IPC 调用）
        if hasattr(eval_envs, "get_metrics"):
            metrics_list = eval_envs.get_metrics()
            # 只保留前 n_threads 个环境的数据（每个 thread 的第一个 episode）
            for metrics in metrics_list[:n_threads]:
                if metrics:
                    all_metrics.append(metrics)
        # 回退：检查 eval_envs 是否有 envs 属性（ShareDummyVecEnv 的情况）
        elif hasattr(eval_envs, "envs"):
            # 只处理前 n_threads 个环境
            for env in eval_envs.envs[:n_threads]:
                # 检查是否是 MMARLEnvInterfaceWithPluginsBase
                if isinstance(env, MMARLEnvInterfaceWithPluginsBase):
                    metrics = env.get_metrics_results()
                    if metrics:
                        # 对于每个 metric，只保留第一个值（第一个 episode）
                        filtered_metrics = {}
                        for key, value in metrics.items():
                            if isinstance(value, (int, float)):
                                filtered_metrics[key] = value
                            elif isinstance(value, (list, np.ndarray)):
                                # 只保留第一个值
                                if len(value) > 0:
                                    filtered_metrics[key] = float(value[0])
                            else:
                                filtered_metrics[key] = value
                        all_metrics.append(filtered_metrics)
        else:
            # 如果不是 VecEnv，直接检查是否是 MMARLEnvInterfaceWithPluginsBase
            if isinstance(eval_envs, MMARLEnvInterfaceWithPluginsBase):
                metrics = eval_envs.get_metrics_results()
                if metrics:
                    # 对于每个 metric，只保留第一个值（第一个 episode）
                    filtered_metrics = {}
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            filtered_metrics[key] = value
                        elif isinstance(value, (list, np.ndarray)):
                            # 只保留第一个值
                            if len(value) > 0:
                                filtered_metrics[key] = float(value[0])
                        else:
                            filtered_metrics[key] = value
                    all_metrics.append(filtered_metrics)

        if not all_metrics:
            return None

        # 合并所有环境的 metric 结果（取平均值）
        merged_metrics: dict[str, Any] = {}
        for metrics_dict in all_metrics:
            for key, value in metrics_dict.items():
                if key not in merged_metrics:
                    merged_metrics[key] = []
                # value 已经是标量（经过过滤）
                if isinstance(value, (int, float)):
                    merged_metrics[key].append(float(value))
                else:
                    merged_metrics[key].append(value)

        # 计算平均值
        avg_metrics: dict[str, float] = {}
        for key, values in merged_metrics.items():
            if values:
                # 计算平均值（只处理数值类型）
                if all(isinstance(v, (int, float)) for v in values):
                    avg_value = float(np.mean(values))
                    avg_metrics[key] = avg_value

        return avg_metrics if avg_metrics else None

    def _collect_eval_metrics_per_thread(
        self,
    ) -> tuple[list[dict[str, float | None]], dict[str, float]] | None:
        """
        收集每个 thread 的第一个 episode 的 metrics

        与 _collect_eval_metrics_first_episode_only() 的区别：
        - 原方法：只返回平均值
        - 新方法：返回每个 thread 的详细数据和平均值

        :return: (per_thread_metrics, avg_metrics) 元组
            - per_thread_metrics: 每个 thread 的 metrics 列表（每个元素是一个 dict）
            - avg_metrics: 所有 threads 的平均值
            如果无法收集则返回 None
        """
        if self._runner is None:
            return None

        # 检查是否有 eval_envs
        if not hasattr(self._runner, "eval_envs") or self._runner.eval_envs is None:
            return None

        from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase

        # 获取 n_eval_rollout_threads（每个 thread 对应一个环境）
        n_threads = getattr(
            getattr(self.experiment.algo_cfg, "eval", None),
            "n_eval_rollout_threads",
            1,
        )

        # 收集所有环境的 metric 结果
        all_metrics: list[dict[str, float]] = []
        eval_envs = self._runner.eval_envs

        # 优先使用 get_metrics() 方法（支持 ShareSubprocVecEnv 的 IPC 调用）
        if hasattr(eval_envs, "get_metrics"):
            metrics_list = eval_envs.get_metrics()
            # 只保留前 n_threads 个环境的数据（每个 thread 的第一个 episode）
            # 确保每个 thread 都被处理，即使 metrics 为空
            for i, metrics in enumerate(metrics_list[:n_threads]):
                # 对于每个 metric，只保留第一个值（第一个 episode）
                filtered_metrics: dict[str, float] = {}
                if metrics:
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            filtered_metrics[key] = float(value)
                        elif isinstance(value, (list, np.ndarray)):
                            # 只保留第一个值
                            if len(value) > 0:
                                filtered_metrics[key] = float(value[0])
                        else:
                            # 跳过非数值类型
                            continue
                # 即使 filtered_metrics 为空，也添加到 all_metrics（后续会统一 keys）
                all_metrics.append(filtered_metrics)
        # 回退：检查 eval_envs 是否有 envs 属性（ShareDummyVecEnv 的情况）
        elif hasattr(eval_envs, "envs"):
            # 只处理前 n_threads 个环境
            for env in eval_envs.envs[:n_threads]:
                # 检查是否是 MMARLEnvInterfaceWithPluginsBase
                if isinstance(env, MMARLEnvInterfaceWithPluginsBase):
                    metrics = env.get_metrics_results()
                    if metrics:
                        # 对于每个 metric，只保留第一个值（第一个 episode）
                        filtered_metrics: dict[str, float] = {}
                        for key, value in metrics.items():
                            if isinstance(value, (int, float)):
                                filtered_metrics[key] = float(value)
                            elif isinstance(value, (list, np.ndarray)):
                                # 只保留第一个值
                                if len(value) > 0:
                                    filtered_metrics[key] = float(value[0])
                            else:
                                # 跳过非数值类型
                                continue
                        if filtered_metrics:
                            all_metrics.append(filtered_metrics)
        else:
            # 如果不是 VecEnv，直接检查是否是 MMARLEnvInterfaceWithPluginsBase
            if isinstance(eval_envs, MMARLEnvInterfaceWithPluginsBase):
                metrics = eval_envs.get_metrics_results()
                if metrics:
                    # 对于每个 metric，只保留第一个值（第一个 episode）
                    filtered_metrics: dict[str, float] = {}
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            filtered_metrics[key] = float(value)
                        elif isinstance(value, (list, np.ndarray)):
                            # 只保留第一个值
                            if len(value) > 0:
                                filtered_metrics[key] = float(value[0])
                        else:
                            # 跳过非数值类型
                            continue
                    if filtered_metrics:
                        all_metrics.append(filtered_metrics)

        if not all_metrics:
            return None

        # ═══════════════════════════════════════════════════════════════
        # 统一所有 thread 的 metrics keys（确保每个 thread 都有相同的 keys）
        # ═══════════════════════════════════════════════════════════════
        # 收集所有可能的 metric keys（从所有 thread 中）
        all_keys: set[str] = set()
        for metrics_dict in all_metrics:
            all_keys.update(metrics_dict.keys())

        # 确保每个 thread 的 metrics 字典都包含所有 keys
        # 如果某个 thread 缺少某个 key，则设置为 None（在输出时显示为 "-"）
        normalized_metrics: list[dict[str, float | None]] = []
        for metrics_dict in all_metrics:
            normalized_dict: dict[str, float | None] = {}
            for key in all_keys:
                normalized_dict[key] = metrics_dict.get(key)  # 如果不存在则为 None
            normalized_metrics.append(normalized_dict)

        # 合并所有环境的 metric 结果（取平均值，只统计非 None 的值）
        merged_metrics: dict[str, list[float]] = {}
        for metrics_dict in normalized_metrics:
            for key, value in metrics_dict.items():
                if value is not None:
                    if key not in merged_metrics:
                        merged_metrics[key] = []
                    # value 已经是标量（经过过滤）
                    if isinstance(value, (int, float)):
                        merged_metrics[key].append(float(value))

        # 计算平均值（只统计有值的 thread）
        avg_metrics: dict[str, float] = {}
        for key, values in merged_metrics.items():
            if values:
                # 计算平均值（只处理数值类型）
                if all(isinstance(v, (int, float)) for v in values):
                    avg_value = float(np.mean(values))
                    avg_metrics[key] = avg_value

        if not avg_metrics:
            return None

        # 将 normalized_metrics 转换回 dict[str, float]（None 值会被过滤掉）
        # 但为了输出时能显示 "-"，我们需要保留 None
        # 所以返回类型改为 dict[str, float | None]
        per_thread_metrics_final: list[dict[str, float | None]] = normalized_metrics

        return (per_thread_metrics_final, avg_metrics)

    def _log_eval_metrics_first_episode_only(self) -> None:
        """
        收集 eval 环境的 metric 结果并 log 到 wandb（只统计每个 thread 的第一个 episode）

        与 _log_eval_metrics() 的区别：
        - 原方法：统计所有 episode 的 metric 数据
        - 新方法：只统计每个 thread 的第一个 episode 数据
        """
        if not self._wandb_initialized:
            return

        # 收集 metrics（只统计第一个 episode）
        avg_metrics = self._collect_eval_metrics_first_episode_only()
        if not avg_metrics:
            return

        import wandb
        from mmarl.framework.core.configs.configs import WandbConfig

        wandb_cfg: WandbConfig | None = self.experiment.wandb
        metric_prefix = wandb_cfg.metric_prefix if wandb_cfg else ""

        # 添加前缀并 log 到 wandb
        wandb_metrics: dict[str, float] = {}
        for key, value in avg_metrics.items():
            wandb_key = f"{metric_prefix}{key}" if metric_prefix else key
            wandb_metrics[wandb_key] = value

        if wandb_metrics:
            wandb.log(wandb_metrics)

    def _output_eval_metrics_first_episode_only(self) -> None:
        """
        输出 eval 环境的 metric 结果（只统计每个 thread 的第一个 episode）

        与 _output_eval_metrics() 的区别：
        - 原方法：统计所有 episode 的 metric 数据
        - 新方法：只统计每个 thread 的第一个 episode 数据，并显示每个 thread 的详细数据

        输出格式：
        - 多列表格：显示每个 thread 的 metrics 和平均值
        - JSON 文件：保存详细的 per_thread 数据和平均值
        """
        # 收集 metrics（每个 thread 的详细数据和平均值）
        result = self._collect_eval_metrics_per_thread()
        if result is None:
            # 回退到平均值输出
            avg_metrics = self._collect_eval_metrics_first_episode_only()
            if not avg_metrics:
                return
            per_thread_metrics = []
            avg_metrics_only = avg_metrics
        else:
            per_thread_metrics, avg_metrics_only = result

        import json

        # ═══════════════════════════════════════════════════════════════
        # 1. 保存到 JSON 文件（扩展格式：包含 per_thread 和 average）
        # ═══════════════════════════════════════════════════════════════
        if self._new_arch_logs_dir is not None:
            # _new_arch_logs_dir 已经是 logs_dir / run_group / mode
            # 添加 results/ 子目录
            metrics_dir = self._new_arch_logs_dir / "results"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            metrics_file = metrics_dir / "metrics.json"

            # 构建扩展的 JSON 数据结构
            # 过滤掉 None 值（JSON 不支持 None，使用 null）
            json_data: dict[str, Any] = {
                "per_thread": [
                    {
                        "thread_id": i,
                        "metrics": {k: v for k, v in metrics.items() if v is not None},
                    }
                    for i, metrics in enumerate(per_thread_metrics)
                ],
                "average": avg_metrics_only,
            }

            # 保存 JSON
            with open(metrics_file, "w", encoding="utf-8") as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            print(f"✓ Metrics 已保存到: {metrics_file}")

        # ═══════════════════════════════════════════════════════════════
        # 2. 使用 rich table 打印多列摘要（每个 thread 一列 + 平均值列）
        # ═══════════════════════════════════════════════════════════════
        try:
            from rich.table import Table
            from rich.console import Console

            # 解析 metrics 键名，提取 metric 名称和统计类型
            # 例如：package_angle_avg -> (package_angle, avg)
            stat_suffixes = [
                "_cnt",
                "_avg",
                "_sum",
                "_var",
                "_std",
                "_freq_distribute",
                "_freq_larger_than",
            ]

            # 解析平均值的 metrics，构建 metric_groups 结构
            metric_groups: dict[str, dict[str, float]] = {}
            for key, value in avg_metrics_only.items():
                metric_name = key
                stat_type = "value"

                # 查找最长的匹配后缀（处理嵌套情况，如 freq_larger_than）
                for suffix in sorted(stat_suffixes, key=len, reverse=True):
                    if key.endswith(suffix):
                        metric_name = key[: -len(suffix)]
                        stat_type = suffix[1:]  # 去掉前导下划线
                        break

                if metric_name not in metric_groups:
                    metric_groups[metric_name] = {}
                metric_groups[metric_name][stat_type] = value

            # ═══════════════════════════════════════════════════════════════
            # 表格 1：每个 thread 的详细数据
            # ═══════════════════════════════════════════════════════════════
            n_threads = len(per_thread_metrics)
            if n_threads > 0:
                # 创建每个 thread 的表格
                per_thread_table = Table(
                    title="Eval Once Metrics - Per Thread (First Episode Only)",
                    show_header=True,
                    header_style="bold cyan",
                )
                per_thread_table.add_column("Metric", style="cyan", no_wrap=False)
                per_thread_table.add_column("Type", style="green")

                # 添加每个 thread 的列（简化表头：只显示数字）
                for thread_id in range(n_threads):
                    per_thread_table.add_column(
                        str(thread_id),
                        justify="right",
                        style="yellow",
                    )

                # 按 metric 名称排序，然后按统计类型排序
                sorted_metrics = sorted(metric_groups.items())
                for metric_name, stats in sorted_metrics:
                    # 统计类型的显示顺序
                    stat_order = [
                        "cnt",
                        "avg",
                        "std",
                        "var",
                        "sum",
                        "freq_distribute",
                        "freq_larger_than",
                    ]
                    sorted_stats = sorted(
                        stats.items(),
                        key=lambda x: (
                            stat_order.index(x[0]) if x[0] in stat_order else 999,
                            x[0],
                        ),
                    )

                    # 添加行：首行显示 metric 名称，后续行留空
                    first_row = True
                    for stat_type, _ in sorted_stats:
                        # 构建完整的 metric 键名（用于查找每个 thread 的值）
                        metric_key = (
                            f"{metric_name}_{stat_type}"
                            if stat_type != "value"
                            else metric_name
                        )

                        # 收集每个 thread 的值
                        thread_values: list[str] = []
                        for thread_metrics in per_thread_metrics:
                            thread_value = thread_metrics.get(metric_key)
                            if thread_value is not None:
                                if isinstance(thread_value, float):
                                    thread_values.append(f"{thread_value:.2f}")
                                else:
                                    thread_values.append(str(thread_value))
                            else:
                                thread_values.append(
                                    "-"
                                )  # 缺失值显示为 "-"（None 或 key 不存在）

                        # 首行显示 metric 名称，后续行留空
                        metric_display = metric_name if first_row else ""

                        # 构建行数据：Metric | Type | 0 | 1 | ...
                        row_data = [metric_display, stat_type] + thread_values

                        per_thread_table.add_row(
                            *row_data,
                            end_section=(
                                stat_type == sorted_stats[-1][0]
                            ),  # 每组最后一行加分隔线
                        )
                        first_row = False

                console = Console()
                console.print(per_thread_table)
                print()  # 空行分隔

            # ═══════════════════════════════════════════════════════════════
            # 表格 2：平均值汇总
            # ═══════════════════════════════════════════════════════════════
            avg_table = Table(
                title="Eval Once Metrics - Average (First Episode Only)",
                show_header=True,
                header_style="bold cyan",
            )
            avg_table.add_column("Metric", style="cyan", no_wrap=False)
            avg_table.add_column("Type", style="green")
            avg_table.add_column("Value", justify="right", style="bold yellow")

            # 按 metric 名称排序，然后按统计类型排序
            sorted_metrics = sorted(metric_groups.items())
            for metric_name, stats in sorted_metrics:
                # 统计类型的显示顺序
                stat_order = [
                    "cnt",
                    "avg",
                    "std",
                    "var",
                    "sum",
                    "freq_distribute",
                    "freq_larger_than",
                ]
                sorted_stats = sorted(
                    stats.items(),
                    key=lambda x: (
                        stat_order.index(x[0]) if x[0] in stat_order else 999,
                        x[0],
                    ),
                )

                # 添加行：首行显示 metric 名称，后续行留空
                first_row = True
                for stat_type, avg_value in sorted_stats:
                    # 格式化平均值（保留四位小数）
                    if isinstance(avg_value, float):
                        avg_value_str = f"{avg_value:.4f}"
                    else:
                        avg_value_str = str(avg_value)

                    # 首行显示 metric 名称，后续行留空
                    metric_display = metric_name if first_row else ""

                    avg_table.add_row(
                        metric_display,
                        stat_type,
                        avg_value_str,
                        end_section=(
                            stat_type == sorted_stats[-1][0]
                        ),  # 每组最后一行加分隔线
                    )
                    first_row = False

            console = Console()
            console.print(avg_table)
        except ImportError:
            # 如果没有 rich，使用普通打印
            print("\n=== Eval Once Metrics (First Episode Only) ===")
            if per_thread_metrics:
                print("\nPer Thread Metrics:")
                for thread_id, thread_metrics in enumerate(per_thread_metrics):
                    print(f"\nThread {thread_id}:")
                    for key, value in sorted(thread_metrics.items()):
                        if value is None:
                            print(f"  {key}: -")
                        elif isinstance(value, float):
                            print(f"  {key}: {value:.2f}")
                        else:
                            print(f"  {key}: {value}")
            print("\nAverage Metrics:")
            for key, value in sorted(avg_metrics_only.items()):
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")
