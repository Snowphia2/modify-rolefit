"""
═══════════════════════════════════════════════════════════════════
MultiWalker 压力测试
═══════════════════════════════════════════════════════════════════
在多个角度的上坡场景上评估模型鲁棒性。

运行方式：
    uv run python eval_v2.py --run runs.eval.mw_stress_test
"""

from configs.root_config import RootConfig
from configs.algorithms.mappo import get_mappo_config
from configs.tasks.eval_config import (
    EvalTaskConfig,
    GeneralEvalSettings,
    EvalModelConfig,
)
from eval_framework.environments.multiwalker.configs import (
    get_default_env_config,
    get_stress_test_scenarios,
)


def get_config() -> RootConfig:
    """
    返回 MultiWalker 压力测试配置

    配置特点：
    - 算法：MAPPO
    - 环境：MultiWalker（默认配置）
    - 场景：多角度压力测试（baseline, 10/15/20度上坡）
    - Episodes：100
    - 模型：从 handpicked 目录加载
    """
    # 创建任务配置
    task = EvalTaskConfig()

    # 自定义评估参数
    task.general = GeneralEvalSettings(
        seed=42,
        eval_episodes=100,
        eval_threads=50,
    )

    # 自定义模型路径
    task.model = EvalModelConfig(
        save_group="handpicked",
        model_path="default",
    )

    # 组装根配置
    return RootConfig(
        algorithm=get_mappo_config(),
        environment_name="multiwalker",
        env_config=get_default_env_config(),
        scenarios=get_stress_test_scenarios(),  # 多场景压力测试
        task=task,
    )
