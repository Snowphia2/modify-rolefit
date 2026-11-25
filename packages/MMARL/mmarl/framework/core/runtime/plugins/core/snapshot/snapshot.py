"""
快照管理器：创建实验快照和符号链接

职责：
1. 创建 customized_env 快照（复制 Python 文件到 results）
2. 创建 config 快照（复制 config.py 到 results）
3. 创建 logs -> results 符号链接
"""

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv
else:
    BaseCustomizedEnv = Any

from ..path_manager.path_manager import PathManager


class SnapshotManager:
    """
    快照管理器

    负责创建实验快照和符号链接，确保实验可复现。
    """

    def __init__(
        self,
        customized_env: type["BaseCustomizedEnv"],
        config_file_path: Path,
        results_dir: Path,
        logs_dir: Path,
        mode: str,
        run_group: str,
        source_files: tuple[Path, ...] = (),
    ):
        """
        初始化快照管理器

        :param customized_env: CustomizedEnv 类
        :param config_file_path: config.py 文件路径
        :param results_dir: results 根目录（new_arch/results/）
        :param logs_dir: logs 根目录（new_arch/runs/{组织文件夹}/{助记词}/logs/）
        :param mode: 运行模式（train/eval/render）
        :param run_group: HARL 的 run_group（如 "251231/1116/21-252-mapdn"）
        """
        self.customized_env = customized_env
        self.config_file_path = config_file_path
        self.results_dir = results_dir
        self.logs_dir = logs_dir
        self.mode = mode
        self.run_group = run_group
        self.source_files = source_files

        # 从 run_group 提取日期（YYMMDD，第一部分）
        self.date_prefix = run_group.split("/")[0]

        # 使用 PathManager 获取标准路径
        (
            self.results_run_dir,
            self.result_dir,
            self.snapshot_dir,
        ) = PathManager.get_results_paths(results_dir, run_group, mode)

        # logs: logs/YYMMDD/HHmm/ss-mmm-env/mode/
        # 保持和 results 相同的结构
        self.logs_run_dir = PathManager.get_logs_path(logs_dir, run_group, mode)

    def create_snapshots(self) -> None:
        """
        创建所有快照

        包括：
        1. customized_env 快照
        2. config 快照
        3. logs -> results 符号链接
        """
        # 创建 results 目录
        self.results_run_dir.mkdir(parents=True, exist_ok=True)

        # 1. 创建 customized_env 快照
        self._snapshot_customized_env()

        # 2. 创建 config 快照
        self._snapshot_config()

        if self.customized_env.snapshot_modules or self.source_files:
            from .sources import capture_sources
            capture_sources(self.results_run_dir / 'source_snapshot',
                            self.customized_env.snapshot_modules, self.source_files)

        # 3. 创建符号链接
        self._create_symlink()

    def _snapshot_customized_env(self) -> None:
        """
        创建 customized_env 快照

        复制 customized_env 目录下的所有 Python 文件到 results。
        """
        # 获取 customized_env 类所在的目录
        import inspect

        env_file = Path(inspect.getfile(self.customized_env)).resolve()
        env_dir = env_file.parent

        # 目标目录（使用 PathManager 返回的 snapshot_dir）
        snapshot_dir = self.snapshot_dir
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        # 复制所有 Python 文件
        for py_file in env_dir.rglob("*.py"):
            # 计算相对路径
            rel_path = py_file.relative_to(env_dir)
            target_file = snapshot_dir / rel_path

            # 创建目标目录
            target_file.parent.mkdir(parents=True, exist_ok=True)

            # 复制文件
            shutil.copy2(py_file, target_file)

    def _snapshot_config(self) -> None:
        """
        创建 config 快照

        复制 config.py 文件到 results。
        """
        target_file = self.results_run_dir / "config_snapshot.py"
        shutil.copy2(self.config_file_path, target_file)

    def _create_symlink(self) -> None:
        """
        创建 logs -> results 符号链接

        在 logs 目录下创建指向 results 的符号链接。
        """
        # 创建 logs 目录
        self.logs_run_dir.mkdir(parents=True, exist_ok=True)

        # 创建符号链接：logs/{run_group}/{mode}/results -> results/{run_group}/{mode}/result
        symlink_path = self.logs_run_dir / "results"
        target_path = self.result_dir

        # 如果符号链接已存在，先删除
        if symlink_path.exists() or symlink_path.is_symlink():
            symlink_path.unlink()

        # 创建符号链接（使用相对路径）
        relative_target = Path(os.path.relpath(target_path, symlink_path.parent))
        symlink_path.symlink_to(relative_target)
