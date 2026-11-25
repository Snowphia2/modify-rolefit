"""
Entrypoint 测试

包含：
- Unit Tests: 验证配置转换逻辑
- Wiring Tests: 验证 Entrypoint 与 Runner 的组装
"""

from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint


class TestEntrypoint(BaseTrainEntrypoint):
    """测试用的 Entrypoint 子类"""

    def __init__(self, experiment):
        super().__init__(experiment)

    def create_runner(self, runner_cls, harl_cfg):
        """组装测试使用轻量运行器，通过公开扩展点替换实际学习器。"""
        return runner_cls(**harl_cfg)


class TestBaseEntrypoint:
    """测试 BaseEntrypoint 的核心功能"""

    def test_initialization(self, minimal_experiment_config):
        """测试 Entrypoint 初始化"""
        entrypoint = TestEntrypoint(minimal_experiment_config)
        assert entrypoint.experiment == minimal_experiment_config
        assert entrypoint._runner is None
        assert entrypoint._wandb_initialized is False

    def test_build_runner(self, minimal_experiment_config):
        """测试 _build_runner 方法是否正确初始化 Runner"""
        entrypoint = TestEntrypoint(minimal_experiment_config)
        runner = entrypoint._build_runner("train", "test_exp")

        assert runner is not None
        assert entrypoint._runner == runner
        assert hasattr(runner, "init_kwargs")
        assert "args" in runner.init_kwargs
        assert "algo_args" in runner.init_kwargs
        assert "env_args" in runner.init_kwargs

        # 验证配置传递
        assert runner.init_kwargs["args"]["env"] == minimal_experiment_config.env_id.harl_name
        assert runner.init_kwargs["args"]["algo"] == minimal_experiment_config.algo_id.harl_name
        assert runner.init_kwargs["args"]["exp_name"] == "test_exp"

    def test_to_harl_config(self, minimal_experiment_config):
        """测试 _to_harl_config 配置转换"""
        entrypoint = TestEntrypoint(minimal_experiment_config)
        harl_config = entrypoint._to_harl_config("train", "test_exp")

        assert isinstance(harl_config, dict)
        assert "args" in harl_config
        assert "algo_args" in harl_config
        assert "env_args" in harl_config

        # 验证基本结构
        args = harl_config["args"]
        assert args["env"] == minimal_experiment_config.env_id.harl_name
        assert args["algo"] == minimal_experiment_config.algo_id.harl_name
        assert args["exp_name"] == "test_exp"

        # 验证 algo_args 和 env_args 不为空
        assert isinstance(harl_config["algo_args"], dict)
        assert isinstance(harl_config["env_args"], dict)

    def test_run_method(self, minimal_experiment_config, mocker):
        """测试 run 方法是否正确执行训练流程"""
        # 模拟 input 函数，避免交互式提示
        mocker.patch("builtins.input", return_value="test_mnemonic")

        entrypoint = TestEntrypoint(minimal_experiment_config)

        # 验证 run 方法执行
        entrypoint.run(exp_name="test_run", mnemonic="test_mnemonic")

        # 验证 runner 已创建并调用 run
        assert entrypoint._runner is not None
        assert entrypoint._runner.run_called is True

    def test_run_without_mnemonic(self, minimal_experiment_config, mocker):
        """测试不提供 mnemonic 时是否会提示输入"""
        mock_input = mocker.patch("builtins.input", return_value="interactive_mnemonic")

        entrypoint = TestEntrypoint(minimal_experiment_config)
        entrypoint.run(exp_name="test_run")

        mock_input.assert_called_once()
        assert entrypoint._mnemonic == "interactive_mnemonic"
