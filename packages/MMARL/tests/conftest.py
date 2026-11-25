"""
测试共享 Fixtures

包含：
- mock_wandb: 屏蔽 wandb 真实网络请求，验证调用参数
- minimal_hydra_cfg: 一个最小化的、合法的 HydraRunConfig 实例
- dummy_runner_cls: 一个伪造的 Runner 类，用于 Wiring Test，记录 __init__ 参数
"""

import pytest
from unittest.mock import Mock
from mmarl.framework.core.configs.configs import ExperimentConfig, WandbConfig, BaseEnvConfig, BaseAlgoConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.configs.algo_id import AlgoId


@pytest.fixture
def mock_wandb(mocker):
    """Mock wandb 库，防止真实网络请求"""
    mock = mocker.patch("mmarl.framework.core.runtime.entrypoints.base.wandb")
    mock.init = Mock()
    mock.tensorboard.patch = Mock()
    mock.define_metric = Mock()
    mock.log = Mock()
    mock.log_model = Mock()
    mock.finish = Mock()
    return mock


@pytest.fixture
def dummy_runner_cls():
    """
    伪造的 Runner 类，用于 Wiring Test

    记录 __init__ 参数，提供简单的 run/eval/render 方法
    """

    class DummyRunner:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.run_called = False
            self.eval_called = False
            self.render_called = False
            self.save_dir = "dummy_save_dir"

        def run(self):
            self.run_called = True

        def eval(self):
            self.eval_called = True

        def render(self, mode="rgb_array"):
            self.render_called = True
            return ([], [])

        def close(self):
            pass

    return DummyRunner


@pytest.fixture
def minimal_experiment_config(dummy_runner_cls):
    """
    最小化的合法 ExperimentConfig 实例

    包含：
    - 简单的 env_id 和 algo_id
    - 禁用 wandb（避免测试时的网络请求）
    - 使用 dummy_runner_cls 作为 runner
    """
    # 创建最小化的环境和算法配置
    class MinimalEnvConfig(BaseEnvConfig):
        max_cycles = 5

    class MinimalAlgoConfig(BaseAlgoConfig):
        pass

    # 创建最小配置
    experiment = ExperimentConfig(
        env_id=EnvId.PETTINGZOO_MW,
        env_cfg=MinimalEnvConfig(),
        algo_id=AlgoId.MAPPO,
        algo_cfg=MinimalAlgoConfig(),
        wandb=WandbConfig(enabled=False),
    )

    # 直接设置 _runner_cls 实例变量
    experiment.algo_id._runner_cls = dummy_runner_cls

    return experiment
