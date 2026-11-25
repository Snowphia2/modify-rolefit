"""
═══════════════════════════════════════════════════════════════════
MultiWalker Baseline 训练
═══════════════════════════════════════════════════════════════════
基础训练配置（预留，未来实现）

运行方式：
    uv run python train_v2.py --run runs.train.mw_baseline_train
"""

from configs.root_config import RootConfig
from configs.algorithms.mappo import get_mappo_config
from configs.tasks.train_config import TrainTaskConfig, WandbConfig, ModelSaveConfig
from eval_framework.environments.multiwalker.configs import (
    get_default_env_config,
    get_default_train_scenarios,
)


def get_config() -> RootConfig:
    """
    返回 MultiWalker 基础训练配置

    配置特点：
    - 算法：MAPPO
    - 环境：MultiWalker（默认配置）
    - 场景：训练场景（raw + move）
    - Wandb：关闭
    """
    # 创建任务配置
    task = TrainTaskConfig()

    # 自定义 wandb
    task.wandb = WandbConfig(
        enabled=False,
        wandb_project="mw_train_v2",
        wandb_group="baseline",
        wandb_name="mappo",
    )

    # 自定义模型保存
    task.model_save = ModelSaveConfig(
        save_group="latest",
        save_interval=10,
    )

    # 组装根配置
    return RootConfig(
        algorithm=get_mappo_config(),
        environment_name="multiwalker",
        env_config=get_default_env_config(),
        scenarios=get_default_train_scenarios(),
        task=task,
    )
