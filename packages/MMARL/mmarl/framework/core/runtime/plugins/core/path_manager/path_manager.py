"""
统一的路径管理器

职责：
1. 生成标准 run_group（统一时间戳格式）
2. 提供标准路径拼接接口
3. 统一管理所有路径生成逻辑

设计原则：
- 单一职责：只负责路径生成和拼接，不负责目录创建
- 统一格式：所有模式使用相同的 run_group 格式
- 职责分离：路径生成、快照管理、任务调度各司其职
"""

import time
from pathlib import Path


class PathManager:
    """
    统一的路径管理器

    提供统一的路径生成和拼接接口，确保所有模式使用相同的路径格式。
    """

    @staticmethod
    def generate_run_group(identifier: str) -> str:
        """
        生成标准 run_group

        格式：YYMMDD/HHmm/ss-mmm-{identifier}
        例如：260111/1530/42-158-pettingzoo_mw

        :param identifier: 标识符（env_name 或 "eval_batch"）
        :return: run_group 字符串
        """
        now = time.localtime()
        current_time = time.time()

        # YYMMDD/HHmm
        date_part = time.strftime("%y%m%d", now)
        time_part = time.strftime("%H%M", now)

        # ss-mmm
        sec = time.strftime("%S", now)
        ms = str(int(current_time * 1000) % 1000).zfill(3)
        timestamp = f"{sec}-{ms}"

        return f"{date_part}/{time_part}/{timestamp}-{identifier}"

    @staticmethod
    def get_results_paths(
        results_base: Path,
        run_group: str,
        mode: str,
    ) -> tuple[Path, Path, Path]:
        """
        获取 results 目录下的标准路径

        :param results_base: results 根目录
        :param run_group: run_group 字符串
        :param mode: 运行模式（train/eval/render）
        :return: (results_run_dir, result_dir, snapshot_dir)
            - results_run_dir: results/{run_group}/{mode}/
            - result_dir: results/{run_group}/{mode}/result/
            - snapshot_dir: results/{run_group}/{mode}/customized_env_snapshot/
        """
        results_run_dir = results_base / run_group / mode
        result_dir = results_run_dir / "result"
        snapshot_dir = results_run_dir / "customized_env_snapshot"
        return results_run_dir, result_dir, snapshot_dir

    @staticmethod
    def get_logs_path(
        logs_base: Path,
        run_group: str,
        mode: str,
    ) -> Path:
        """
        获取 logs 目录下的标准路径

        :param logs_base: logs 根目录
        :param run_group: run_group 字符串
        :param mode: 运行模式（train/eval/render）
        :return: logs 路径（logs_base/{run_group}/{mode}/）
        """
        return logs_base / run_group / mode

    @staticmethod
    def get_eval_task_logs_path(
        task_base_dir: Path,
        run_group: str,
    ) -> Path:
        """
        获取 eval_runs 任务的 logs 路径（新结构）

        :param task_base_dir: 任务目录（如 eval_runs/260108/terrain_comparison/）
        :param run_group: run_group 字符串
        :return: 任务 logs 路径（task_base_dir/logs/{run_group}/）
        """
        return task_base_dir / "logs" / run_group
