"""
Checkpoint 批量评估工具

提供 TrainedCheckpointSpec、EvalTaskConfig、EvalRunner 和 InteractiveSelector
用于批量评估多个 checkpoint 并生成对比 CSV。
"""

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from common_logger import get_logger

try:
    from simple_term_menu import TerminalMenu
except ImportError:
    TerminalMenu = None  # type: ignore[assignment]

# 延迟导入以避免循环依赖
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mmarl.framework.core.configs.algo_id import AlgoId
else:
    AlgoId = None  # type: ignore[assignment, misc]

logger = get_logger(__name__)


class EvalMode(str, Enum):
    """评估模式枚举"""

    EVAL = "EVAL"
    EVAL_ONCE = "EVAL_ONCE"
    EVAL_EVERY = "EVAL_EVERY"


@dataclass
class TrainedCheckpointSpec:
    """单个已训练 checkpoint 的配置"""

    name: str  # 助记词，如 "baseline_run"
    path: str  # checkpoint 目录绝对路径
    algo_id: "AlgoId | None" = None  # 算法类型，None 表示使用配置默认值
    module_path: str | None = None  # 强制使用的 module（为空则走任务默认）
    default_overrides: list[str] = field(
        default_factory=list
    )  # 默认 hydra 参数，如 ["eval_env_cfg.baseline_compatible_obs=True"]


@dataclass
class EnvSpec:
    """单个评估环境的配置"""

    name: str  # 环境助记词，如 "baseline_env"
    module_path: str  # 运行的 module 路径，如 "sources.new_arch.runs.260102.transient_baseline.config"
    default_overrides: list[str] = field(
        default_factory=list
    )  # 环境特定的默认参数，如 ["eval_env_cfg.terrain_roughness=0"]


@dataclass
class EvalTaskConfig:
    """评估任务配置"""

    task_name: str  # 任务名，如 "terrain_comparison"
    module_path: str  # 运行的 module，如 "sources.new_arch.runs.260102.transient_baseline.config"
    checkpoints: list[TrainedCheckpointSpec]  # 要评估的 checkpoint 列表
    extra_overrides: list[str] = field(
        default_factory=list
    )  # 额外参数，如 ["eval_env_cfg.terrain_roughness=0"]
    parallel: bool = True  # 是否并行执行
    n_threads: int = 15  # 每个 eval 的线程数
    eval_mode: EvalMode = EvalMode.EVAL_EVERY  # 评估模式


@dataclass
class CrossProductEvalConfig:
    """n checkpoints × m envs 交叉测试配置"""

    task_name: str  # 任务名，如 "cross_env_comparison"
    envs: list[EnvSpec]  # m 个环境
    checkpoints: list[TrainedCheckpointSpec]  # n 个 checkpoint
    extra_overrides: list[str] = field(
        default_factory=list
    )  # 全局额外参数，如 ["eval_env_cfg.terrain_roughness=0"]
    parallel: bool = True  # 是否并行执行
    n_threads: int = 10  # 每个 eval 的线程数
    eval_mode: EvalMode = EvalMode.EVAL  # 评估模式


class EvalRunner:
    """批量评估执行器"""

    def __init__(self, task_base_dir: str | Path):
        """
        初始化 EvalRunner

        :param task_base_dir: 任务目录路径（如 eval_runs/260108/terrain_comparison/）
        """
        self.task_base_dir = Path(task_base_dir)

    def _build_command(
        self, checkpoint: TrainedCheckpointSpec, task_config: EvalTaskConfig
    ) -> str:
        """
        构建单个 eval 命令

        :param checkpoint: checkpoint 配置
        :param task_config: 任务配置
        :return: 完整的命令字符串
        """
        # 基础命令
        module_path = checkpoint.module_path or task_config.module_path
        cmd_parts = [
            "uv",
            "run",
            "-m",
            module_path,
            f"mode={task_config.eval_mode.value}",
            f'checkpoint.path="{checkpoint.path}"',
        ]

        # 添加默认参数
        cmd_parts.extend(checkpoint.default_overrides)

        # ════════════════════════════════════════════════════════════════
        # 添加额外参数：根据 algo_id 调整覆盖路径
        # ════════════════════════════════════════════════════════════════
        # 如果 checkpoint 指定了 algo_id（如 HAPPO/HASAC），
        # 则需要调整配置覆盖路径：
        # - eval_algo_cfg.* → multi_algo_eval.{algo_name}.*
        # ════════════════════════════════════════════════════════════════
        extra_overrides = task_config.extra_overrides
        if checkpoint.algo_id is not None:
            # 将 eval_algo_cfg.* 路径替换为 multi_algo_eval.{algo_name}.*
            algo_name = checkpoint.algo_id.name.lower()  # HAPPO → happo
            extra_overrides = [
                override.replace("eval_algo_cfg.", f"multi_algo_eval.{algo_name}.")
                if override.startswith("eval_algo_cfg.")
                else override
                for override in extra_overrides
            ]

        cmd_parts.extend(extra_overrides)

        # 如果 checkpoint 指定了 algo_id，添加到命令参数
        if checkpoint.algo_id is not None:
            cmd_parts.append(f"algo_id={checkpoint.algo_id.name}")

        # 设置 run_group（用于控制输出位置）
        # 格式：eval_runs/{task_name}/{checkpoint_name}
        # 使用 + 前缀添加新字段（因为 run_group 不在 RunConfig 中）
        run_group = f"eval_runs/{task_config.task_name}/{checkpoint.name}"
        cmd_parts.append(f'+run_group.manual_path="{run_group}"')

        return " ".join(cmd_parts)

    def _run_parallel(self, commands: list[str]) -> None:
        """
        并行执行多个命令

        :param commands: 命令列表
        """
        processes = []
        for i, cmd in enumerate(commands):
            print(f"🚀 启动: {cmd}")  # 不使用logger.info，因为它会截断

            # 不使用 PIPE，让输出直接显示在终端，避免缓冲区阻塞
            process = subprocess.Popen(cmd, shell=True)
            processes.append((process, cmd))

        # 等待所有进程完成
        logger.info(f"⏳ 等待 {len(processes)} 个评估任务完成...")

        for i, (process, cmd) in enumerate(processes):
            process.wait()

            if process.returncode != 0:
                print(f"❌ 命令失败: {cmd}...")
            else:
                logger.info(f"✅ 完成: {cmd[:100]}...")

    def _find_metrics_json(
        self, checkpoint: TrainedCheckpointSpec, task_config: EvalTaskConfig
    ) -> Path | None:
        """
        查找 checkpoint 对应的 metrics.json 文件（标准化路径）

        :param checkpoint: checkpoint 配置
        :param task_config: 任务配置
        :return: metrics.json 路径，如果不存在则返回 None
        """
        # ═══════════════════════════════════════════════════════════════
        # 标准化路径：只查找 results/eval_runs 下的文件
        # run_group: eval_runs/{task_name}/{checkpoint_name}
        # 实际路径：sources/new_arch/results/eval_runs/{task_name}/{checkpoint_name}/eval/results/metrics.json
        # ═══════════════════════════════════════════════════════════════
        results_dir = Path("sources/new_arch/results")
        metrics_path = (
            results_dir
            / "eval_runs"
            / task_config.task_name
            / checkpoint.name
            / "eval_every"
            / "result"
            / "metrics.json"
        )

        logger.info(
            f"🔍 查找 metrics.json: checkpoint={checkpoint.name}, path={metrics_path}"
        )

        if metrics_path.exists():
            logger.info(f"   ✅ 找到: {metrics_path}")
            return metrics_path
        else:
            logger.warning(f"   ❌ 未找到: {metrics_path}")
            return None

    def _parse_metrics(self, metrics_json_path: Path) -> dict[str, dict[str, float]]:
        """
        解析 metrics.json，提取 metric_name -> {type: value} 的映射

        :param metrics_json_path: metrics.json 文件路径
        :return: metric_groups 字典
        """
        with open(metrics_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        avg_metrics = data.get("average", {})
        if not avg_metrics:
            return {}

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

        metric_groups: dict[str, dict[str, float]] = {}
        for key, value in avg_metrics.items():
            if value is None:
                continue

            metric_name = key
            stat_type = "value"

            # 处理 freq_larger_than 类型的 metrics（格式：delta_angle > 0）
            # 这些 metrics 的 key 包含 " > "，需要特殊处理
            if " > " in key:
                # 例如：delta_angle > 0 -> metric_name="delta_angle > 0", stat_type="value"
                metric_name = key
                stat_type = "value"
            else:
                # 查找最长的匹配后缀（处理嵌套情况，如 freq_larger_than）
                for suffix in sorted(stat_suffixes, key=len, reverse=True):
                    if key.endswith(suffix):
                        metric_name = key[: -len(suffix)]
                        stat_type = suffix[1:]  # 去掉前导下划线
                        break

            if metric_name not in metric_groups:
                metric_groups[metric_name] = {}
            metric_groups[metric_name][stat_type] = float(value)

        return metric_groups

    def _generate_csv(
        self,
        output_dir: Path,
        all_metrics: dict[str, dict[str, dict[str, float]]],
    ) -> Path:
        """
        生成对比 CSV 文件

        :param output_dir: 输出目录
        :param all_metrics: {checkpoint_name: metric_groups} 字典
        :return: CSV 文件路径
        """
        import csv

        # 收集所有唯一的 (metric_name, stat_type) 组合
        all_metric_keys: set[tuple[str, str]] = set()
        for metric_groups in all_metrics.values():
            for metric_name, stats in metric_groups.items():
                for stat_type in stats.keys():
                    all_metric_keys.add((metric_name, stat_type))

        # 排序：先按 metric_name，再按 stat_type
        stat_order = [
            "cnt",
            "avg",
            "std",
            "var",
            "sum",
            "freq_distribute",
            "freq_larger_than",
            "value",
        ]

        sorted_metric_keys = sorted(
            all_metric_keys,
            key=lambda x: (
                x[0],  # metric_name
                stat_order.index(x[1]) if x[1] in stat_order else 999,
                x[1],  # stat_type
            ),
        )

        # 创建 CSV
        output_dir.mkdir(parents=True, exist_ok=True)

        # 添加时间戳到文件名，避免下载时冲突
        timestamp = time.strftime("%y%m%d_%H%M")
        csv_path = output_dir / f"summary_{timestamp}.csv"

        checkpoint_names = list(all_metrics.keys())

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # 表头：Metric | Type | checkpoint1 | checkpoint2 | ...
            writer.writerow(["Metric", "Type"] + checkpoint_names)

            # 写入数据行
            for metric_name, stat_type in sorted_metric_keys:
                row = [metric_name, stat_type]
                for checkpoint_name in checkpoint_names:
                    value = (
                        all_metrics[checkpoint_name]
                        .get(metric_name, {})
                        .get(stat_type, None)
                    )
                    if value is not None:
                        row.append(f"{value:.4f}")
                    else:
                        row.append("")
                writer.writerow(row)

        print(f"✓ CSV 已保存到: {csv_path}")  # 不使用logger.info，因为它会截断
        return csv_path

    def run(self, task_config: EvalTaskConfig) -> None:
        """
        执行评估任务

        :param task_config: 任务配置
        """
        logger.info(f"📋 任务: {task_config.task_name}")
        logger.info(f"📦 Checkpoints ({len(task_config.checkpoints)}):")
        for cp in task_config.checkpoints:
            logger.info(f"  - {cp.name}")

        # 使用 PathManager 生成 run_group
        from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import PathManager

        run_group = PathManager.generate_run_group("eval_batch")

        # 使用 PathManager 获取输出路径
        output_dir = PathManager.get_eval_task_logs_path(self.task_base_dir, run_group)
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"📁 输出目录: {output_dir}")  # 不使用logger.info，因为它会截断

        # 构建命令
        commands = [
            self._build_command(cp, task_config) for cp in task_config.checkpoints
        ]

        # 执行评估
        if task_config.parallel:
            self._run_parallel(commands)
        else:
            for cmd in commands:
                print(f"🚀 执行: {cmd}")  # 不使用logger.info，因为它会截断
                os.system(cmd)

        # 收集 metrics
        logger.info("📊 收集评估结果...")
        all_metrics: dict[str, dict[str, dict[str, float]]] = {}
        missing_checkpoints = []
        found_metrics_files: dict[str, Path] = {}  # checkpoint_name -> metrics_path

        for checkpoint in task_config.checkpoints:
            metrics_json = self._find_metrics_json(checkpoint, task_config)
            if metrics_json is None:
                logger.warning(f"⚠️  未找到 {checkpoint.name} 的 metrics.json")
                missing_checkpoints.append(checkpoint.name)
                continue

            logger.info(f"✓ 找到 {checkpoint.name}: {metrics_json}")
            metric_groups = self._parse_metrics(metrics_json)
            all_metrics[checkpoint.name] = metric_groups
            found_metrics_files[checkpoint.name] = metrics_json

        if not all_metrics:
            logger.error("❌ 没有找到任何 metrics.json 文件")
            return

        # 生成 CSV
        csv_path = self._generate_csv(output_dir, all_metrics)

        # 生成复现脚本
        self._generate_reproduce_script(output_dir, task_config, commands, csv_path)

        # ═══════════════════════════════════════════════════════════════
        # 复制 metrics 到任务 logs 目录
        # ═══════════════════════════════════════════════════════════════
        self._copy_metrics_to_logs(output_dir, found_metrics_files)

        # ═══════════════════════════════════════════════════════════════
        # 清理 results/eval_runs 下的本轮 logs 目录
        # ═══════════════════════════════════════════════════════════════
        self._cleanup_results_eval_runs(task_config, found_metrics_files)

        # ═══════════════════════════════════════════════════════════════
        # 输出失败的 checkpoint 列表
        # ═══════════════════════════════════════════════════════════════
        if missing_checkpoints:
            logger.warning("=" * 60)
            logger.warning("❌ 以下 checkpoint eval 失败（未找到 metrics.json）:")
            for cp_name in missing_checkpoints:
                logger.warning(f"  - {cp_name}")
            logger.warning("=" * 60)
        else:
            logger.info("✅ 所有 checkpoint eval 成功完成")

    def _generate_reproduce_script(
        self,
        output_dir: Path,
        task_config: EvalTaskConfig,
        commands: list[str],
        csv_path: Path,
    ) -> None:
        """
        生成复现脚本

        :param output_dir: 输出目录
        :param task_config: 任务配置
        :param commands: 命令列表
        :param csv_path: CSV 文件路径
        """
        script_path = output_dir / "reproduce.sh"

        with open(script_path, "w", encoding="utf-8") as f:
            f.write("#!/bin/bash\n")
            f.write(f"# 复现评估任务: {task_config.task_name}\n")
            f.write(f"# CSV 结果: {csv_path}\n")
            f.write("#\n")
            f.write("# 执行所有评估命令:\n")
            f.write("\n")
            for cmd in commands:
                f.write(f"{cmd}\n")
                f.write("\n")

        os.chmod(script_path, 0o755)
        logger.info(f"✓ 复现脚本已保存到: {script_path}")

    def _copy_metrics_to_logs(
        self, output_dir: Path, found_metrics_files: dict[str, Path]
    ) -> None:
        """
        复制本轮 metrics 到任务 logs 目录

        :param output_dir: 输出目录（任务 logs 目录）
        :param found_metrics_files: {checkpoint_name: metrics_path} 字典
        """
        if not found_metrics_files:
            return

        metrics_dir = output_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)

        logger.info("📋 复制 metrics 到任务 logs 目录...")
        for checkpoint_name, metrics_path in found_metrics_files.items():
            # 复制 metrics.json，文件名包含 checkpoint 名称以避免冲突
            target_file = metrics_dir / f"{checkpoint_name}_metrics.json"
            import shutil

            shutil.copy2(metrics_path, target_file)
            logger.info(f"  ✓ 已复制: {checkpoint_name} -> {target_file}")

        logger.info(f"✓ 所有 metrics 已保存到: {metrics_dir}")

    def _cleanup_results_eval_runs(
        self,
        task_config: EvalTaskConfig,
        found_metrics_files: dict[str, Path],
    ) -> None:
        """
        清理 results/eval_runs 下本轮对应的 logs 目录

        :param task_config: 任务配置
        :param found_metrics_files: {checkpoint_name: metrics_path} 字典
        """
        results_dir = Path("sources/new_arch/results")
        eval_runs_base = results_dir / "eval_runs" / task_config.task_name

        if not eval_runs_base.exists():
            logger.info(f"   ℹ️  目录不存在，跳过清理: {eval_runs_base}")
            return

        logger.info("🧹 清理 results/eval_runs 下的本轮 logs 目录...")
        cleaned_count = 0

        for checkpoint_name in found_metrics_files.keys():
            # 清理每个 checkpoint 的目录
            checkpoint_dir = eval_runs_base / checkpoint_name
            if checkpoint_dir.exists():
                import shutil

                try:
                    shutil.rmtree(checkpoint_dir)
                    logger.info(f"  ✓ 已删除: {checkpoint_dir}")
                    cleaned_count += 1
                except Exception as e:
                    logger.warning(f"  ⚠️  删除失败: {checkpoint_dir}, 错误: {e}")

        if cleaned_count > 0:
            logger.info(f"✓ 已清理 {cleaned_count} 个目录")
        else:
            logger.info("   ℹ️  没有需要清理的目录")


class InteractiveSelector:
    """交互式 checkpoint 选择器"""

    def __init__(
        self,
        all_checkpoints: dict[str, TrainedCheckpointSpec],
        task_base_dir: str | Path | None = None,
    ):
        """
        初始化交互式选择器

        :param all_checkpoints: 所有可用的 checkpoint 字典
        :param task_base_dir: 任务目录路径（如 eval_runs/260108/interactive_task/），如果为 None 则使用当前目录
        """
        self.all_checkpoints = all_checkpoints
        if task_base_dir is None:
            self.task_base_dir = Path.cwd()
        else:
            self.task_base_dir = Path(task_base_dir)

    def select_checkpoints(self) -> list[TrainedCheckpointSpec]:
        """
        使用交互式菜单让用户选择 checkpoint

        :return: 选中的 checkpoint 列表
        """
        if TerminalMenu is None:
            # 回退到简单的输入方式
            logger.info("📦 可用的 Checkpoints:")
            checkpoint_list = list(self.all_checkpoints.items())
            for i, (name, cp) in enumerate(checkpoint_list, 1):
                logger.info(f"  {i}. {name}")

            selected_indices = input(
                "\n请选择要评估的 checkpoint（逗号分隔的数字，如 1,3,5）: "
            ).strip()

            if not selected_indices:
                return []

            indices = [int(x.strip()) - 1 for x in selected_indices.split(",")]
            return [
                checkpoint_list[i][1] for i in indices if 0 <= i < len(checkpoint_list)
            ]

        # 使用 simple_term_menu
        checkpoint_names = list(self.all_checkpoints.keys())
        menu = TerminalMenu(
            checkpoint_names,
            title="📦 选择要评估的 checkpoint（空格切换，回车确认）",
            multi_select=True,
            show_multi_select_hint=True,
        )
        selected_indices = menu.show()

        if selected_indices is None:
            return []

        # 处理 selected_indices 可能是 int 或 tuple 的情况
        if isinstance(selected_indices, int):
            selected_indices = (selected_indices,)

        return [self.all_checkpoints[checkpoint_names[i]] for i in selected_indices]

    def get_module_path(self) -> str:
        """
        让用户输入 module_path

        :return: module_path 字符串
        """
        logger.info(
            "📝 请输入 module_path（运行的 module，如 sources.new_arch.runs.260102.transient_baseline.config）:"
        )
        user_input = input("> ").strip()

        if not user_input:
            raise ValueError("module_path 不能为空")

        return user_input

    def get_extra_overrides(self) -> list[str]:
        """
        让用户输入额外参数

        :return: 参数列表
        """
        logger.info("📝 请输入额外参数（空格分隔，直接回车跳过）:")
        user_input = input("> ").strip()

        if not user_input:
            return []

        # 按空格分割
        return user_input.split()

    def run_interactive(self) -> None:
        """完整交互流程：选择 -> 输入参数 -> 运行 eval"""
        logger.info("=" * 60)
        logger.info("🔍 Checkpoint 批量评估工具 - 交互模式")
        logger.info("=" * 60)

        # 选择 checkpoint
        selected_checkpoints = self.select_checkpoints()
        if not selected_checkpoints:
            logger.error("❌ 未选择任何 checkpoint")
            return

        logger.info(f"✓ 已选择 {len(selected_checkpoints)} 个 checkpoint:")
        for cp in selected_checkpoints:
            logger.info(f"  - {cp.name}")

        # 输入 module_path
        module_path = self.get_module_path()

        # 输入额外参数
        extra_overrides = self.get_extra_overrides()

        # 生成任务名（基于时间戳）
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        task_name = f"interactive_{timestamp}"

        # 创建任务配置
        task_config = EvalTaskConfig(
            task_name=task_name,
            module_path=module_path,
            checkpoints=selected_checkpoints,
            extra_overrides=extra_overrides,
            parallel=True,
        )

        # 运行评估
        runner = EvalRunner(task_base_dir=self.task_base_dir)
        runner.run(task_config)

        logger.info("=" * 60)
        logger.info("✅ 评估完成！")
        # 注意：实际路径包含 run_group 子目录，但这里只显示任务目录
        # 实际路径会在 EvalRunner.run() 中记录
        logger.info(f"📊 结果目录: {self.task_base_dir / 'logs'}")
        logger.info("=" * 60)


class CrossProductEvalRunner:
    """n checkpoints × m envs 交叉测试执行器"""

    def __init__(self, task_base_dir: str | Path):
        """
        初始化 CrossProductEvalRunner

        :param task_base_dir: 任务目录路径（如 eval_runs/260108/cross_env_comparison/）
        """
        self.task_base_dir = Path(task_base_dir)

    def _build_command(
        self,
        env: EnvSpec,
        checkpoint: TrainedCheckpointSpec,
        task_config: CrossProductEvalConfig,
    ) -> str:
        """
        构建单个 eval 命令（env × checkpoint 组合）

        :param env: 环境配置
        :param checkpoint: checkpoint 配置
        :param task_config: 任务配置
        :return: 完整的命令字符串
        """
        # 基础命令
        module_path = checkpoint.module_path or env.module_path
        cmd_parts = [
            "uv",
            "run",
            "-m",
            module_path,
            f"mode={task_config.eval_mode.value}",
            f'checkpoint.path="{checkpoint.path}"',
        ]

        # 合并 overrides：env.default + checkpoint.default + global
        cmd_parts.extend(env.default_overrides)
        cmd_parts.extend(checkpoint.default_overrides)
        cmd_parts.extend(task_config.extra_overrides)

        # 如果 checkpoint 指定了 algo_id，添加到命令参数
        if checkpoint.algo_id is not None:
            cmd_parts.append(f"algo_id={checkpoint.algo_id.name}")

        # 设置 run_group（用于控制输出位置）
        # 格式：eval_runs/{task_name}/{env_name}/{checkpoint_name}
        run_group = f"eval_runs/{task_config.task_name}/{env.name}/{checkpoint.name}"
        cmd_parts.append(f'+run_group.manual_path="{run_group}"')

        return " ".join(cmd_parts)

    def _run_parallel(self, commands: list[str]) -> None:
        """
        并行执行多个命令

        :param commands: 命令列表
        """
        processes = []
        for i, cmd in enumerate(commands):
            logger.info(f"🚀 启动 [{i + 1}/{len(commands)}]: {cmd[:100]}...")

            # 不使用 PIPE，让输出直接显示在终端，避免缓冲区阻塞
            process = subprocess.Popen(cmd, shell=True)
            processes.append((process, cmd))

        # 等待所有进程完成
        logger.info(f"⏳ 等待 {len(processes)} 个评估任务完成...")

        for i, (process, cmd) in enumerate(processes):
            process.wait()

            if process.returncode != 0:
                print(f"❌ 命令失败 [{i + 1}/{len(processes)}]: {cmd}...")
            else:
                logger.info(f"✅ 完成 [{i + 1}/{len(processes)}]: {cmd[:100]}...")

    def _find_metrics_json(
        self,
        env: EnvSpec,
        checkpoint: TrainedCheckpointSpec,
        task_config: CrossProductEvalConfig,
    ) -> Path | None:
        """
        查找 (env, checkpoint) 组合对应的 metrics.json 文件（标准化路径）

        :param env: 环境配置
        :param checkpoint: checkpoint 配置
        :param task_config: 任务配置
        :return: metrics.json 路径，如果不存在则返回 None
        """
        # ═══════════════════════════════════════════════════════════════
        # 标准化路径：只查找 results/eval_runs 下的文件
        # run_group: eval_runs/{task_name}/{env_name}/{checkpoint_name}
        # 实际路径：sources/new_arch/results/eval_runs/{task_name}/{env_name}/{checkpoint_name}/eval/results/metrics.json
        # ═══════════════════════════════════════════════════════════════
        results_dir = Path("sources/new_arch/results")
        metrics_path = (
            results_dir
            / "eval_runs"
            / task_config.task_name
            / env.name
            / checkpoint.name
            / "eval_every"
            / "result"
            / "metrics.json"
        )

        logger.info(
            f"🔍 查找 metrics.json: env={env.name}, checkpoint={checkpoint.name}, path={metrics_path}"
        )

        if metrics_path.exists():
            logger.info(f"   ✅ 找到: {metrics_path}")
            return metrics_path
        else:
            logger.warning(f"   ❌ 未找到: {metrics_path}")
            return None

    def _parse_metrics(self, metrics_json_path: Path) -> dict[str, dict[str, float]]:
        """
        解析 metrics.json，提取 metric_name -> {type: value} 的映射

        :param metrics_json_path: metrics.json 文件路径
        :return: metric_groups 字典
        """
        with open(metrics_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        avg_metrics = data.get("average", {})
        if not avg_metrics:
            return {}

        # 解析 metrics 键名，提取 metric 名称和统计类型
        stat_suffixes = [
            "_cnt",
            "_avg",
            "_sum",
            "_var",
            "_std",
            "_freq_distribute",
            "_freq_larger_than",
        ]

        metric_groups: dict[str, dict[str, float]] = {}
        for key, value in avg_metrics.items():
            if value is None:
                continue

            metric_name = key
            stat_type = "value"

            # 处理 freq_larger_than 类型的 metrics（格式：delta_angle > 0）
            if " > " in key:
                metric_name = key
                stat_type = "value"
            else:
                # 查找最长的匹配后缀
                for suffix in sorted(stat_suffixes, key=len, reverse=True):
                    if key.endswith(suffix):
                        metric_name = key[: -len(suffix)]
                        stat_type = suffix[1:]  # 去掉前导下划线
                        break

            if metric_name not in metric_groups:
                metric_groups[metric_name] = {}
            metric_groups[metric_name][stat_type] = float(value)

        return metric_groups

    def _generate_excel(
        self,
        output_dir: Path,
        all_metrics: dict[str, dict[str, dict[str, dict[str, float]]]],
    ) -> Path:
        """
        生成 Excel 文件，每个 env 一个 sheet

        :param output_dir: 输出目录
        :param all_metrics: {env_name: {checkpoint_name: metric_groups}} 字典
        :return: Excel 文件路径
        """
        try:
            import openpyxl
            from openpyxl.styles import Font, Alignment
            from openpyxl.utils import get_column_letter
        except ImportError:
            logger.error("❌ 需要安装 openpyxl: uv add openpyxl")
            raise

        # 统计类型排序
        stat_order = [
            "cnt",
            "avg",
            "std",
            "var",
            "sum",
            "freq_distribute",
            "freq_larger_than",
            "value",
        ]

        # 创建 Excel 工作簿
        wb = openpyxl.Workbook()
        assert wb.active is not None
        wb.remove(wb.active)  # 删除默认 sheet

        # 为每个 env 创建一个 sheet
        for env_name, env_metrics in all_metrics.items():
            # 创建 sheet（Excel sheet 名称限制 31 字符）
            sheet_name = env_name[:31] if len(env_name) <= 31 else env_name[:28] + "..."
            ws = wb.create_sheet(title=sheet_name)

            # 收集所有唯一的 (metric_name, stat_type) 组合
            all_metric_keys: set[tuple[str, str]] = set()
            for metric_groups in env_metrics.values():
                for metric_name, stats in metric_groups.items():
                    for stat_type in stats.keys():
                        all_metric_keys.add((metric_name, stat_type))

            # 排序：先按 metric_name，再按 stat_type
            sorted_metric_keys = sorted(
                all_metric_keys,
                key=lambda x: (
                    x[0],  # metric_name
                    stat_order.index(x[1]) if x[1] in stat_order else 999,
                    x[1],  # stat_type
                ),
            )

            checkpoint_names = list(env_metrics.keys())

            # 写入表头
            header = ["Metric", "Type"] + checkpoint_names
            ws.append(header)

            # 设置表头样式
            header_font = Font(bold=True)
            for cell in ws[1]:
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center")

            # 写入数据行
            for metric_name, stat_type in sorted_metric_keys:
                row = [metric_name, stat_type]
                for checkpoint_name in checkpoint_names:
                    value = (
                        env_metrics[checkpoint_name]
                        .get(metric_name, {})
                        .get(stat_type, None)
                    )
                    if value is not None:
                        row.append(str(value))
                    else:
                        row.append("")
                ws.append(row)

            # 调整列宽
            ws.column_dimensions["A"].width = 25  # Metric
            ws.column_dimensions["B"].width = 15  # Type
            for idx, _ in enumerate(checkpoint_names, start=3):
                col_letter = get_column_letter(idx)
                ws.column_dimensions[col_letter].width = 20

        # 保存文件
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%y%m%d_%H%M")
        excel_path = output_dir / f"summary_{timestamp}.xlsx"
        wb.save(excel_path)

        logger.info(f"✓ Excel 已保存到: {excel_path}")
        return excel_path

    def run(self, task_config: CrossProductEvalConfig) -> None:
        """
        执行交叉测试任务

        :param task_config: 任务配置
        """
        logger.info(f"📋 交叉测试任务: {task_config.task_name}")
        logger.info(f"🌍 环境数量: {len(task_config.envs)}")
        for env in task_config.envs:
            logger.info(f"  - {env.name} ({env.module_path})")
        logger.info(f"📦 Checkpoint 数量: {len(task_config.checkpoints)}")
        for cp in task_config.checkpoints:
            logger.info(f"  - {cp.name}")
        logger.info(
            f"🔢 总评估任务数: {len(task_config.envs) * len(task_config.checkpoints)}"
        )

        # 使用 PathManager 生成 run_group
        from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import PathManager

        run_group = PathManager.generate_run_group("eval_batch")

        # 使用 PathManager 获取输出路径
        output_dir = PathManager.get_eval_task_logs_path(self.task_base_dir, run_group)
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"📁 输出目录: {output_dir}")

        # 构建命令（env × checkpoint 笛卡尔积）
        commands = []
        for env in task_config.envs:
            for checkpoint in task_config.checkpoints:
                cmd = self._build_command(env, checkpoint, task_config)
                commands.append(cmd)

        # 执行评估
        if task_config.parallel:
            self._run_parallel(commands)
        else:
            for cmd in commands:
                logger.info(f"🚀 执行: {cmd[:100]}...")
                os.system(cmd)

        # 收集 metrics（按 env 分组）
        logger.info("📊 收集评估结果...")
        collected_metrics: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        missing_combinations = []
        found_metrics_files: dict[
            tuple[str, str], Path
        ] = {}  # (env_name, checkpoint_name) -> metrics_path

        for env in task_config.envs:
            env_metrics: dict[str, dict[str, dict[str, float]]] = {}
            for checkpoint in task_config.checkpoints:
                metrics_json = self._find_metrics_json(env, checkpoint, task_config)
                if metrics_json is None:
                    logger.warning(
                        f"⚠️  未找到 ({env.name}, {checkpoint.name}) 的 metrics.json"
                    )
                    missing_combinations.append((env.name, checkpoint.name))
                    continue

                logger.info(f"✓ 找到 ({env.name}, {checkpoint.name}): {metrics_json}")
                metric_groups = self._parse_metrics(metrics_json)
                env_metrics[checkpoint.name] = metric_groups
                found_metrics_files[(env.name, checkpoint.name)] = metrics_json

            if env_metrics:
                collected_metrics[env.name] = env_metrics

        if not collected_metrics:
            logger.error("❌ 没有找到任何 metrics.json 文件")
            return

        # 生成 Excel
        excel_path = self._generate_excel(output_dir, collected_metrics)

        # 生成复现脚本
        self._generate_reproduce_script(output_dir, task_config, commands, excel_path)

        # ═══════════════════════════════════════════════════════════════
        # 复制 metrics 到任务 logs 目录
        # ═══════════════════════════════════════════════════════════════
        self._copy_metrics_to_logs(output_dir, found_metrics_files)

        # ═══════════════════════════════════════════════════════════════
        # 清理 results/eval_runs 下的本轮 logs 目录
        # ═══════════════════════════════════════════════════════════════
        self._cleanup_results_eval_runs(task_config, found_metrics_files)

        # ═══════════════════════════════════════════════════════════════
        # 输出失败的 (env, checkpoint) 组合列表
        # ═══════════════════════════════════════════════════════════════
        if missing_combinations:
            logger.warning("=" * 60)
            logger.warning(
                "❌ 以下 (env, checkpoint) 组合 eval 失败（未找到 metrics.json）:"
            )
            for env_name, checkpoint_name in missing_combinations:
                logger.warning(f"  - ({env_name}, {checkpoint_name})")
            logger.warning("=" * 60)
        else:
            logger.info("✅ 所有 (env, checkpoint) 组合 eval 成功完成")

    def _generate_reproduce_script(
        self,
        output_dir: Path,
        task_config: CrossProductEvalConfig,
        commands: list[str],
        excel_path: Path,
    ) -> None:
        """
        生成复现脚本

        :param output_dir: 输出目录
        :param task_config: 任务配置
        :param commands: 命令列表
        :param excel_path: Excel 文件路径
        """
        script_path = output_dir / "reproduce.sh"

        with open(script_path, "w", encoding="utf-8") as f:
            f.write("#!/bin/bash\n")
            f.write(f"# 复现交叉测试任务: {task_config.task_name}\n")
            f.write(f"# Excel 结果: {excel_path}\n")
            f.write("#\n")
            f.write(f"# 环境数量: {len(task_config.envs)}\n")
            f.write(f"# Checkpoint 数量: {len(task_config.checkpoints)}\n")
            f.write(f"# 总任务数: {len(commands)}\n")
            f.write("#\n")
            f.write("# 执行所有评估命令:\n")
            f.write("\n")
            for cmd in commands:
                f.write(f"{cmd}\n")
                f.write("\n")

        os.chmod(script_path, 0o755)
        logger.info(f"✓ 复现脚本已保存到: {script_path}")

    def _copy_metrics_to_logs(
        self,
        output_dir: Path,
        found_metrics_files: dict[tuple[str, str], Path],
    ) -> None:
        """
        复制本轮 metrics 到任务 logs 目录

        :param output_dir: 输出目录（任务 logs 目录）
        :param found_metrics_files: {(env_name, checkpoint_name): metrics_path} 字典
        """
        if not found_metrics_files:
            return

        metrics_dir = output_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)

        logger.info("📋 复制 metrics 到任务 logs 目录...")
        for (env_name, checkpoint_name), metrics_path in found_metrics_files.items():
            # 复制 metrics.json，文件名包含 env 和 checkpoint 名称以避免冲突
            target_file = metrics_dir / f"{env_name}_{checkpoint_name}_metrics.json"
            import shutil

            shutil.copy2(metrics_path, target_file)
            logger.info(f"  ✓ 已复制: ({env_name}, {checkpoint_name}) -> {target_file}")

        logger.info(f"✓ 所有 metrics 已保存到: {metrics_dir}")

    def _cleanup_results_eval_runs(
        self,
        task_config: CrossProductEvalConfig,
        found_metrics_files: dict[tuple[str, str], Path],
    ) -> None:
        """
        清理 results/eval_runs 下本轮对应的 logs 目录

        :param task_config: 任务配置
        :param found_metrics_files: {(env_name, checkpoint_name): metrics_path} 字典
        """
        results_dir = Path("sources/new_arch/results")
        eval_runs_base = results_dir / "eval_runs" / task_config.task_name

        if not eval_runs_base.exists():
            logger.info(f"   ℹ️  目录不存在，跳过清理: {eval_runs_base}")
            return

        logger.info("🧹 清理 results/eval_runs 下的本轮 logs 目录...")
        cleaned_count = 0

        for env_name, checkpoint_name in found_metrics_files.keys():
            # 清理每个 (env, checkpoint) 组合的目录
            combination_dir = eval_runs_base / env_name / checkpoint_name
            if combination_dir.exists():
                import shutil

                try:
                    shutil.rmtree(combination_dir)
                    logger.info(f"  ✓ 已删除: {combination_dir}")
                    cleaned_count += 1
                except Exception as e:
                    logger.warning(f"  ⚠️  删除失败: {combination_dir}, 错误: {e}")

        if cleaned_count > 0:
            logger.info(f"✓ 已清理 {cleaned_count} 个目录")
        else:
            logger.info("   ℹ️  没有需要清理的目录")
