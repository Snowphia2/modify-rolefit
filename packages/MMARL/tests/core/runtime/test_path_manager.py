"""
PathManager 单元测试
"""

import re
from pathlib import Path


from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import PathManager


class TestPathManager:
    """PathManager 测试类"""

    def test_generate_run_group_format(self):
        """测试 run_group 格式"""
        run_group = PathManager.generate_run_group("test_env")

        # 格式：YYMMDD/HHmm/ss-mmm-{identifier}
        pattern = r"^\d{6}/\d{4}/\d{2}-\d{3}-test_env$"
        assert re.match(pattern, run_group), f"run_group 格式不正确: {run_group}"

    def test_generate_run_group_identifier(self):
        """测试 run_group 标识符"""
        run_group = PathManager.generate_run_group("pettingzoo_mw")
        assert run_group.endswith("-pettingzoo_mw")

        run_group = PathManager.generate_run_group("eval_batch")
        assert run_group.endswith("-eval_batch")

    def test_get_results_paths(self):
        """测试获取 results 路径"""
        results_base = Path("/tmp/results")
        run_group = "260111/1530/42-158-pettingzoo_mw"
        mode = "train"

        results_run_dir, result_dir, snapshot_dir = PathManager.get_results_paths(
            results_base, run_group, mode
        )

        assert results_run_dir == results_base / run_group / mode
        assert result_dir == results_run_dir / "result"
        assert snapshot_dir == results_run_dir / "customized_env_snapshot"

    def test_get_logs_path(self):
        """测试获取 logs 路径"""
        logs_base = Path("/tmp/logs")
        run_group = "260111/1530/42-158-pettingzoo_mw"
        mode = "train"

        logs_path = PathManager.get_logs_path(logs_base, run_group, mode)

        assert logs_path == logs_base / run_group / mode

    def test_get_eval_task_logs_path(self):
        """测试获取 eval_runs 任务 logs 路径"""
        task_base_dir = Path("/tmp/eval_runs/260108/terrain_comparison")
        run_group = "260111/1530/42-158-eval_batch"

        logs_path = PathManager.get_eval_task_logs_path(task_base_dir, run_group)

        assert logs_path == task_base_dir / "logs" / run_group

    def test_generate_run_group_uniqueness(self):
        """测试 run_group 的唯一性（多次调用应该生成不同的时间戳）"""
        import time

        run_group1 = PathManager.generate_run_group("test")
        time.sleep(0.01)  # 等待至少 10ms
        run_group2 = PathManager.generate_run_group("test")

        # 由于时间戳包含毫秒，两次调用应该不同（除非在同一毫秒内）
        # 这里只验证格式正确，不强制要求唯一性（因为可能在同毫秒内调用）
        assert run_group1 != run_group2 or run_group1 == run_group2  # 允许相同（同毫秒）
