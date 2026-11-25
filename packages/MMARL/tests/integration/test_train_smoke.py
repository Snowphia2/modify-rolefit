"""
真实训练冒烟测试

运行 HARL 训练循环 1-2 个 step，验证程序不崩溃
"""

import pytest
import tempfile
from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.configs.configs import (
    ExperimentConfig,
    WandbConfig,
    BaseEnvConfig,
    BaseAlgoConfig,
)
from typing import Any
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId


class TestEntrypoint(BaseTrainEntrypoint):
    """测试用的 Entrypoint 子类"""

    def __init__(self, experiment):
        super().__init__(experiment)


@pytest.fixture
def smoke_experiment_config():
    """
    用于冒烟测试的极小配置

    配置特点：
    - n_rollout_threads=1（单线程）
    - num_env_steps=100（保证至少触发一次收集）
    - episode_length=5（极短 episode）
    - cuda=False（不使用 GPU）
    - use_eval=False（避免 eval assert 报错）
    """

    # 创建最小化的环境和算法配置
    class MinimalEnvConfig(BaseEnvConfig):
        max_cycles = 5

        def to_harl_env_args(self) -> dict[str, Any]:
            """
            转换为 HARL 期望的 env_args 结构

            确保包含 custom 字段，以避免 KeyError
            """
            return {
                "n_walkers": 3,
                "max_cycles": self.max_cycles,
                "custom": {"use_angle_reward": False},
            }

    class MinimalAlgoConfig(BaseAlgoConfig):
        pass

    experiment = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=MinimalEnvConfig(),
        algo_id=AlgoId.MAPPO,
        algo_cfg=MinimalAlgoConfig(),
        wandb=WandbConfig(enabled=False),
    )

    # 配置极小的训练参数
    experiment.algo_cfg.train.n_rollout_threads = 1
    experiment.algo_cfg.train.num_env_steps = 100
    experiment.algo_cfg.train.episode_length = 5
    # experiment.algo_cfg.train.cuda = False

    # 禁用 eval
    experiment.algo_cfg.eval.use_eval = False

    return experiment


@pytest.mark.integration
def test_train_smoke(smoke_experiment_config):
    """
    真实训练冒烟测试

    运行 1-2 个 step 并验证程序不崩溃
    """
    # 创建临时目录用于保存结果
    with tempfile.TemporaryDirectory():
        entrypoint = TestEntrypoint(smoke_experiment_config)

        # 执行训练
        entrypoint.run(exp_name="smoke_test", mnemonic="smoke_test_mnemonic")

        # 验证程序不崩溃
        assert entrypoint._runner is not None
        assert hasattr(entrypoint._runner, "run_called")

        # 验证是否生成了日志文件
        results_dir = entrypoint._setup_results_dir()
        assert results_dir.exists()

        # 检查是否有 run_group 目录
        run_group = entrypoint._generate_run_group("train")
        run_dir = results_dir / run_group
        assert run_dir.exists()

        # 检查是否有 train 模式的结果目录
        train_dir = run_dir / "train"
        assert train_dir.exists()

        # 检查是否有日志文件
        logs_dir = train_dir / "logs"
        assert logs_dir.exists()
