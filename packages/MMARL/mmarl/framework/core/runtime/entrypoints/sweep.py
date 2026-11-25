"""
BaseSweepEntrypoint: Sweep 超参数搜索入口

设计原则：
- 单一职责：只负责 sweep 初始化和 agent 启动
- 解耦设计：sweep yaml 独立定义，与 Python 配置分离
- 并发控制：使用 joblib 实现延迟启动，避免资源竞争
"""

import os
import re
import subprocess
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING

from common_logger import get_logger

if TYPE_CHECKING:
    from mmarl.framework.core.configs.configs import SweepConfig

logger = get_logger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# Agent 执行函数（顶层定义，供 joblib 调用）
# ════════════════════════════════════════════════════════════════════════════


def _run_wandb_agent(sweep_id: str, delay: int = 0) -> None:
    """
    执行单个 wandb agent

    注意：此函数必须定义在模块顶层，否则 joblib 无法 pickle。

    :param sweep_id: wandb sweep ID
    :param delay: 启动延迟（秒）
    """
    if delay > 0:
        logger.info("延迟 %ds 启动 agent: %s", delay, sweep_id)
        sleep(delay)

    cmd = f"wandb agent {sweep_id}"
    logger.info("启动 agent: %s", sweep_id)
    os.system(cmd)
    logger.info("完成 agent: %s", sweep_id)


# ════════════════════════════════════════════════════════════════════════════
# BaseSweepEntrypoint
# ════════════════════════════════════════════════════════════════════════════


class BaseSweepEntrypoint:
    """
    Sweep 入口点基类

    职责：
    - 读取 sweep yaml 配置
    - 初始化 wandb sweep（获取 sweep_id）
    - 并发启动多个 wandb agents

    使用方式：
    ```python
    # 在 CustomizedEnv 中指定
    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from mmarl.framework.core.runtime.entrypoints.sweep import BaseSweepEntrypoint
        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
            sweep=BaseSweepEntrypoint,
        )
    ```
    """

    def __init__(self, sweep_cfg: "SweepConfig", config_file_path: Path):
        """
        初始化 Sweep 入口点

        :param sweep_cfg: Sweep 配置对象
        :param config_file_path: config.py 文件路径（用于解析相对路径）
        """
        self.sweep_cfg = sweep_cfg
        self.config_file_path = config_file_path

    def run(self) -> None:
        """
        执行 Sweep 流程

        1. 解析 sweep yaml 路径
        2. 初始化 sweep（如果没有 sweep_id）
        3. 并发启动 agents
        """
        # ─────────────────────────────────────────────────────────────────
        # 1. 获取 sweep_id（初始化或复用）
        # ─────────────────────────────────────────────────────────────────
        if self.sweep_cfg.sweep_id is not None:
            sweep_id = self.sweep_cfg.sweep_id
            logger.info("使用已有 sweep_id: %s", sweep_id)
        else:
            # 解析 yaml 路径并初始化 sweep
            yaml_path = self._resolve_yaml_path()
            sweep_id = self._init_sweep(yaml_path)

        # ─────────────────────────────────────────────────────────────────
        # 2. 并发启动 agents
        # ─────────────────────────────────────────────────────────────────
        self._launch_agents(sweep_id)

    def _resolve_yaml_path(self) -> Path:
        """
        解析 sweep yaml 文件路径

        优先级：
        1. 如果 yaml_path 是绝对路径，直接使用
        2. 否则，相对于 config.py 所在目录解析

        :return: yaml 文件的绝对路径
        :raises ValueError: 如果 yaml_path 未配置或文件不存在
        """
        if self.sweep_cfg.yaml_path is None:
            raise ValueError(
                "sweep.yaml_path 未配置。请指定 sweep yaml 文件路径，"
                "或使用 sweep.sweep_id 指定已有的 sweep ID。"
            )

        yaml_path = Path(self.sweep_cfg.yaml_path)

        # 如果是相对路径，相对于 config.py 解析
        if not yaml_path.is_absolute():
            config_dir = self.config_file_path.parent
            yaml_path = config_dir / yaml_path

        # 验证文件存在
        if not yaml_path.exists():
            raise ValueError(
                f"Sweep yaml 文件不存在: {yaml_path}\n"
                f"请确保文件路径正确，或创建 sweep yaml 配置文件。"
            )

        return yaml_path.resolve()

    def _init_sweep(self, yaml_path: Path) -> str:
        """
        初始化 wandb sweep

        调用 `wandb sweep <yaml_path>` 并解析输出获取 sweep_id。

        :param yaml_path: sweep yaml 文件路径
        :return: sweep_id（格式如 entity/project/sweep_id）
        :raises RuntimeError: 如果初始化失败
        """
        logger.info("正在初始化 wandb sweep: %s", yaml_path)

        # 调用 wandb sweep
        result = subprocess.run(
            ["wandb", "sweep", str(yaml_path)],
            capture_output=True,
            text=True,
            cwd=yaml_path.parent,  # 在 yaml 所在目录执行
        )

        # 检查执行结果
        if result.returncode != 0:
            raise RuntimeError(
                f"wandb sweep 初始化失败:\n"
                f"stdout: {result.stdout}\n"
                f"stderr: {result.stderr}"
            )

        # 从输出中解析 sweep_id
        # 输出格式示例: "wandb: Created sweep with ID: abc123"
        # 或: "Create sweep with ID: entity/project/abc123"
        output = result.stdout + result.stderr

        # 尝试多种模式匹配
        patterns = [
            r"wandb agent (\S+/\S+/\S+)",  # entity/project/sweep_id
            r"Created sweep with ID: (\S+)",  # sweep_id only
            r"sweep with ID: (\S+)",  # sweep_id only
        ]

        sweep_id = None
        for pattern in patterns:
            match = re.search(pattern, output)
            if match:
                sweep_id = match.group(1)
                break

        if sweep_id is None:
            raise RuntimeError(
                f"无法从 wandb sweep 输出中解析 sweep_id:\n{output}"
            )

        logger.info("✓ Sweep 初始化成功，sweep_id: %s", sweep_id)
        print(f"\n{'='*60}")
        print(f"Sweep ID: {sweep_id}")
        print(f"{'='*60}")
        print("如需单独启动 agents，可使用以下命令：")
        print(f"  sweep.sweep_id={sweep_id}")
        print(f"{'='*60}\n")

        return sweep_id

    def _launch_agents(self, sweep_id: str) -> None:
        """
        并发启动 wandb agents

        使用 joblib 并发执行，每个 agent 依次延迟启动以避免资源竞争。

        :param sweep_id: wandb sweep ID
        """
        from joblib import Parallel, delayed

        n_agents = self.sweep_cfg.n_agents
        agent_delay = self.sweep_cfg.agent_delay

        logger.info("启动 %d 个并发 agents，sweep_id: %s", n_agents, sweep_id)

        # 使用 joblib 并发执行
        # 每个 agent 延迟 i * agent_delay 秒启动
        Parallel(n_jobs=n_agents)(
            delayed(_run_wandb_agent)(sweep_id, i * agent_delay)
            for i in range(n_agents)
        )

        logger.info("所有 agents 执行完成")

