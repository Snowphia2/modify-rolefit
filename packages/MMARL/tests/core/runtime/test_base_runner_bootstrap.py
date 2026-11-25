"""BaseRunner bootstrap 迁移测试。"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

import mmarl.framework.core.runtime.base_runner as base_runner_module
import mmarl.framework.core.runtime.off_policy_base_runner as off_policy_module
import mmarl.framework.core.runtime.on_policy_base_runner as on_policy_module
import harl.runners.off_policy_base_runner as harl_off_policy_module
import harl.runners.on_policy_base_runner as harl_on_policy_module
from harl.runners.off_policy_base_runner import OffPolicyBaseRunner as HarlOffPolicyBaseRunner
from harl.runners.on_policy_base_runner import OnPolicyBaseRunner as HarlOnPolicyBaseRunner
from mmarl.framework.core.runtime.base_runner import BaseRunner
from mmarl.framework.core.runtime.off_policy_base_runner import OffPolicyBaseRunner
from mmarl.framework.core.runtime.on_policy_base_runner import OnPolicyBaseRunner


class _WriterStub:
    def export_scalars_to_json(self, _path: str) -> None:
        return None

    def close(self) -> None:
        return None


class _LoggerStub:
    def close(self) -> None:
        return None


class _ActionSpaceStub:
    def __init__(self) -> None:
        self.seed_history: list[int] = []

    def seed(self, value: int) -> None:
        self.seed_history.append(value)


class _EnvStub:
    def __init__(self) -> None:
        self.observation_space = [object(), object()]
        self.action_space = [_ActionSpaceStub(), _ActionSpaceStub()]
        self.share_observation_space = [object()]

    def close(self) -> None:
        return None


class _ActorAlgoStub:
    def __init__(self, *_args, **_kwargs) -> None:
        self.actor = object()


class _OnPolicyActorBufferStub:
    def __init__(self, *_args, **_kwargs) -> None:
        pass


class _OnPolicyCriticStub:
    def __init__(self, *_args, **_kwargs) -> None:
        self.critic = object()


class _OnPolicyCriticBufferStub:
    def __init__(self, *_args, **_kwargs) -> None:
        pass


class _OffPolicyCriticStub:
    def __init__(self, *_args, **_kwargs) -> None:
        pass


class _OffPolicyBufferStub:
    def __init__(self, *_args, **_kwargs) -> None:
        pass


class _ValueNormStub:
    def __init__(self, *_args, **_kwargs) -> None:
        pass


class _OnPolicyRunnerNoInit:
    def __init__(self, *_args, **_kwargs) -> None:
        raise AssertionError("不应调用 HARL __init__")

    def run(self) -> str:
        return "run"

    def eval(self) -> str:
        return "eval"

    def eval_once(self) -> str:
        return "eval_once"

    def eval_every_thread_sync(self) -> str:
        return "eval_every"

    def render(self, _render_mode: str = "human") -> str:
        return "render"


class _OffPolicyRunnerNoInit:
    def __init__(self, *_args, **_kwargs) -> None:
        raise AssertionError("不应调用 HARL __init__")

    def run(self) -> str:
        return "run"

    def eval(self, _step: int = 0) -> str:
        return "eval"

    def eval_once(self, _step: int = 0) -> str:
        return "eval_once"

    def eval_every_thread_sync(self, _step: int = 0) -> str:
        return "eval_every"

    def render(self, _render_mode: str = "human") -> str:
        return "render"


class _CloseAwareRunner:
    def __init__(self, *_args, **_kwargs) -> None:
        raise AssertionError("不应调用 __init__")

    def close(self) -> None:
        self.closed = True


class _RecordingBaseRunner(BaseRunner):
    def __init__(self, runner_cls, harl_cfg):
        super().__init__(runner_cls, harl_cfg)
        self.calls: list[str] = []

    def _resolve_num_agents(self, resolved_num_agents: int | None) -> int:
        return resolved_num_agents or 1

    def _bootstrap_logger(self) -> None:
        self.calls.append("logger")

    def _bootstrap_seed_device(self) -> None:
        self.calls.append("seed_device")

    def _bootstrap_dirs_and_snapshot(self) -> None:
        self.calls.append("dirs")

    def _bootstrap_process_title(self) -> None:
        self.calls.append("proc_title")

    def _bootstrap_envs(self) -> None:
        self.calls.append("envs")

    def _bootstrap_actors(self) -> None:
        self.calls.append("actors")

    def _bootstrap_algo_components(self) -> None:
        self.calls.append("algo")

    def _bootstrap_extensions(self) -> None:
        self.calls.append("ext")

    def execute(self, mode, *args, **kwargs):
        return mode

    def execute_train(self):
        return "train"

    def _eval_init_runtime(self, mode, step):
        return {"mode": mode, "step": step}

    def _eval_step_kernel(self, mode, runtime):
        return {"eval_dones": [[True]]}

    def _eval_stats_kernel(self, mode, runtime, step_data, done_env, phase):
        if phase == "step":
            return {"should_stop": True}
        return None

    def _render_init_runtime(self, render_mode):
        return {"render_mode": render_mode, "episodes": []}

    def _render_step(self, runtime, episode_idx, step_idx, render_mode):
        runtime["episodes"].append((episode_idx, step_idx, render_mode))
        return {"done": True}

    def _render_collect_outputs(self, runtime, render_mode):
        return runtime["episodes"]


class _ParallelRecordingRunner(_RecordingBaseRunner):
    def _render_parallel(self, render_mode):
        return ("parallel", render_mode)


@pytest.fixture
def _minimal_harl_cfg() -> dict:
    return {
        "args": {"env": "dummy_env", "algo": "dummy_algo", "exp_name": "exp"},
        "algo_args": {
            "model": {"hidden_sizes": [64], "recurrent_n": 1},
            "algo": {
                "share_param": False,
                "fixed_order": True,
                "action_aggregation": "mean",
                "alpha": 0.2,
            },
            "seed": {"seed": 7},
            "device": {"cuda": False},
            "render": {"use_render": False, "render_episodes": 1},
            "train": {
                "n_rollout_threads": 1,
                "use_valuenorm": True,
                "model_dir": None,
            },
            "eval": {"use_eval": True, "n_eval_rollout_threads": 1},
            "logger": {"log_dir": "logs"},
        },
        "env_args": {"state_type": "EP"},
    }


def _patch_common_bootstrap_deps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(base_runner_module, "set_seed", lambda _seed: None)
    monkeypatch.setattr(base_runner_module, "init_device", lambda _device: "cpu")
    monkeypatch.setattr(base_runner_module, "save_config", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        base_runner_module.setproctitle,
        "setproctitle",
        lambda _title: None,
    )

    def _init_dir_stub(*_args, **_kwargs):
        run_dir = tmp_path / "run"
        log_dir = tmp_path / "log"
        save_dir = tmp_path / "save"
        run_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        save_dir.mkdir(parents=True, exist_ok=True)
        return str(run_dir), str(log_dir), str(save_dir), _WriterStub()

    monkeypatch.setattr(base_runner_module, "init_dir", _init_dir_stub)
    monkeypatch.setattr(base_runner_module, "make_train_env", lambda *_args, **_kwargs: _EnvStub())
    monkeypatch.setattr(base_runner_module, "make_eval_env", lambda *_args, **_kwargs: _EnvStub())
    monkeypatch.setattr(
        base_runner_module,
        "make_render_env",
        lambda *_args, **_kwargs: (_EnvStub(), False, False, False, 1),
    )
    monkeypatch.setattr(base_runner_module, "get_num_agents", lambda *_args, **_kwargs: 2)
    monkeypatch.setitem(base_runner_module.ALGO_REGISTRY, "dummy_algo", _ActorAlgoStub)


def _patch_harl_bootstrap_deps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for module in (harl_on_policy_module, harl_off_policy_module):
        monkeypatch.setattr(module, "set_seed", lambda _seed: None)
        monkeypatch.setattr(module, "init_device", lambda _device: "cpu")
        monkeypatch.setattr(module, "save_config", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(module.setproctitle, "setproctitle", lambda _title: None)
        monkeypatch.setattr(module, "make_train_env", lambda *_args, **_kwargs: _EnvStub())
        monkeypatch.setattr(module, "make_eval_env", lambda *_args, **_kwargs: _EnvStub())
        monkeypatch.setattr(
            module,
            "make_render_env",
            lambda *_args, **_kwargs: (_EnvStub(), False, False, False, 1),
        )
        monkeypatch.setattr(module, "get_num_agents", lambda *_args, **_kwargs: 2)

    def _init_dir_stub(*_args, **_kwargs):
        run_dir = tmp_path / "run_harl"
        log_dir = tmp_path / "log_harl"
        save_dir = tmp_path / "save_harl"
        run_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        save_dir.mkdir(parents=True, exist_ok=True)
        return str(run_dir), str(log_dir), str(save_dir), _WriterStub()

    monkeypatch.setattr(harl_on_policy_module, "init_dir", _init_dir_stub)
    monkeypatch.setattr(harl_off_policy_module, "init_dir", _init_dir_stub)
    monkeypatch.setitem(harl_on_policy_module.ALGO_REGISTRY, "dummy_algo", _ActorAlgoStub)
    monkeypatch.setitem(harl_off_policy_module.ALGO_REGISTRY, "dummy_algo", _ActorAlgoStub)
    monkeypatch.setitem(harl_off_policy_module.CRITIC_REGISTRY, "dummy_algo", _OffPolicyCriticStub)


def _on_policy_state_snapshot(runner: object) -> dict[str, object]:
    return {
        "state_type": getattr(runner, "state_type"),
        "share_param": getattr(runner, "share_param"),
        "fixed_order": getattr(runner, "fixed_order"),
        "hidden_sizes": tuple(getattr(runner, "hidden_sizes")),
        "rnn_hidden_size": getattr(runner, "rnn_hidden_size"),
        "recurrent_n": getattr(runner, "recurrent_n"),
        "action_aggregation": getattr(runner, "action_aggregation"),
        "num_agents": getattr(runner, "num_agents"),
        "actor_num": len(getattr(runner, "actor")),
        "actor_buffer_num": len(getattr(runner, "actor_buffer")),
        "has_critic": hasattr(runner, "critic"),
        "critic_buffer_cls": type(getattr(runner, "critic_buffer")).__name__,
        "has_value_normalizer": getattr(runner, "value_normalizer") is not None,
        "run_group": getattr(runner, "run_group"),
        "render_collector_is_none": getattr(runner, "_render_collector") is None,
    }


def _off_policy_state_snapshot(runner: object) -> dict[str, object]:
    action_space_seeds = [
        tuple(space.seed_history) for space in getattr(runner, "action_spaces")
    ]
    return {
        "state_type": getattr(runner, "state_type"),
        "share_param": getattr(runner, "share_param"),
        "fixed_order": getattr(runner, "fixed_order"),
        "latest_eval_avg": getattr(runner, "latest_eval_avg"),
        "policy_freq": getattr(runner, "policy_freq"),
        "task_name": getattr(runner, "task_name"),
        "num_agents": getattr(runner, "num_agents"),
        "actor_num": len(getattr(runner, "actor")),
        "has_critic": hasattr(runner, "critic"),
        "has_buffer": hasattr(runner, "buffer"),
        "has_eval_logger": hasattr(runner, "eval_logger"),
        "agent_deaths_shape": tuple(getattr(runner, "agent_deaths").shape),
        "has_value_normalizer": getattr(runner, "value_normalizer") is not None,
        "total_it": getattr(runner, "total_it"),
        "alpha_values": tuple(getattr(runner, "alpha")),
        "run_group": getattr(runner, "run_group"),
        "action_space_seeds": action_space_seeds,
    }


def test_base_runner_bootstrap_idempotent_and_rebuild(_minimal_harl_cfg):
    runner = _RecordingBaseRunner(_CloseAwareRunner, _minimal_harl_cfg)

    first_obj = runner.bootstrap()
    second_obj = runner.bootstrap()

    assert first_obj is second_obj
    assert runner.calls == [
        "logger",
        "seed_device",
        "dirs",
        "proc_title",
        "envs",
        "actors",
        "algo",
        "ext",
    ]

    runner.close()
    third_obj = runner.bootstrap()
    assert third_obj is not first_obj


def test_base_runner_execute_render_serial_uses_unified_skeleton(_minimal_harl_cfg):
    cfg = copy.deepcopy(_minimal_harl_cfg)
    cfg["algo_args"]["render"]["render_episodes"] = 3
    runner = _RecordingBaseRunner(_CloseAwareRunner, cfg)

    runner.bootstrap()
    result = runner.execute_render("rgb_array")

    assert result == [(0, 1, "rgb_array"), (1, 1, "rgb_array"), (2, 1, "rgb_array")]


def test_base_runner_execute_render_dispatches_parallel(_minimal_harl_cfg):
    runner = _ParallelRecordingRunner(_CloseAwareRunner, _minimal_harl_cfg)
    harl_runner = runner.bootstrap()
    harl_runner.env_num = 2
    harl_runner.manual_expand_dims = False

    result = runner.execute_render("human")

    assert result == ("parallel", "human")


def test_on_policy_bootstrap_extracts_init_steps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    _minimal_harl_cfg,
):
    _patch_common_bootstrap_deps(monkeypatch, tmp_path)

    monkeypatch.setattr(on_policy_module, "OnPolicyActorBuffer", _OnPolicyActorBufferStub)
    monkeypatch.setattr(on_policy_module, "VCritic", _OnPolicyCriticStub)
    monkeypatch.setattr(on_policy_module, "OnPolicyCriticBufferEP", _OnPolicyCriticBufferStub)
    monkeypatch.setattr(on_policy_module, "OnPolicyCriticBufferFP", _OnPolicyCriticBufferStub)
    monkeypatch.setattr(on_policy_module, "ValueNorm", _ValueNormStub)
    monkeypatch.setitem(on_policy_module.LOGGER_REGISTRY, "dummy_env", lambda *_args, **_kwargs: _LoggerStub())

    runner_wrapper = OnPolicyBaseRunner(_OnPolicyRunnerNoInit, _minimal_harl_cfg)
    runner = runner_wrapper.bootstrap()

    assert runner.args["env"] == "dummy_env"
    assert runner.device == "cpu"
    assert runner.num_agents == 2
    assert len(runner.actor) == 2
    assert len(runner.actor_buffer) == 2
    assert hasattr(runner, "critic")
    assert hasattr(runner, "critic_buffer")
    assert isinstance(runner.value_normalizer, _ValueNormStub)
    assert isinstance(runner.logger, _LoggerStub)
    assert runner._render_collector is None


def test_off_policy_bootstrap_extracts_init_steps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    _minimal_harl_cfg,
):
    _patch_common_bootstrap_deps(monkeypatch, tmp_path)

    monkeypatch.setitem(off_policy_module.CRITIC_REGISTRY, "dummy_algo", _OffPolicyCriticStub)
    monkeypatch.setattr(off_policy_module, "OffPolicyBufferEP", _OffPolicyBufferStub)
    monkeypatch.setattr(off_policy_module, "OffPolicyBufferFP", _OffPolicyBufferStub)
    monkeypatch.setattr(off_policy_module, "ValueNorm", _ValueNormStub)
    monkeypatch.setattr(off_policy_module, "get_task_name", lambda *_args, **_kwargs: "dummy_task")
    monkeypatch.setitem(off_policy_module.LOGGER_REGISTRY, "dummy_env", lambda *_args, **_kwargs: _LoggerStub())

    runner_wrapper = OffPolicyBaseRunner(_OffPolicyRunnerNoInit, _minimal_harl_cfg)
    runner = runner_wrapper.bootstrap()

    assert runner.task_name == "dummy_task"
    assert runner.device == "cpu"
    assert runner.num_agents == 2
    assert len(runner.actor) == 2
    assert hasattr(runner, "critic")
    assert hasattr(runner, "buffer")
    assert isinstance(runner.value_normalizer, _ValueNormStub)
    assert isinstance(runner.eval_logger, _LoggerStub)
    assert hasattr(runner, "log_file")
    assert runner.total_it == 0
    assert runner.alpha == [0.2, 0.2]


def test_on_policy_bootstrap_matches_harl_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    _minimal_harl_cfg,
):
    _patch_common_bootstrap_deps(monkeypatch, tmp_path)
    _patch_harl_bootstrap_deps(monkeypatch, tmp_path)

    monkeypatch.setattr(on_policy_module, "OnPolicyActorBuffer", _OnPolicyActorBufferStub)
    monkeypatch.setattr(on_policy_module, "VCritic", _OnPolicyCriticStub)
    monkeypatch.setattr(on_policy_module, "OnPolicyCriticBufferEP", _OnPolicyCriticBufferStub)
    monkeypatch.setattr(on_policy_module, "OnPolicyCriticBufferFP", _OnPolicyCriticBufferStub)
    monkeypatch.setattr(on_policy_module, "ValueNorm", _ValueNormStub)
    monkeypatch.setitem(on_policy_module.LOGGER_REGISTRY, "dummy_env", lambda *_args, **_kwargs: _LoggerStub())

    monkeypatch.setattr(harl_on_policy_module, "OnPolicyActorBuffer", _OnPolicyActorBufferStub)
    monkeypatch.setattr(harl_on_policy_module, "VCritic", _OnPolicyCriticStub)
    monkeypatch.setattr(harl_on_policy_module, "OnPolicyCriticBufferEP", _OnPolicyCriticBufferStub)
    monkeypatch.setattr(harl_on_policy_module, "OnPolicyCriticBufferFP", _OnPolicyCriticBufferStub)
    monkeypatch.setattr(harl_on_policy_module, "ValueNorm", _ValueNormStub)
    monkeypatch.setitem(harl_on_policy_module.LOGGER_REGISTRY, "dummy_env", lambda *_args, **_kwargs: _LoggerStub())

    harl_cfg = copy.deepcopy(_minimal_harl_cfg)
    harl_runner = HarlOnPolicyBaseRunner(
        harl_cfg["args"],
        harl_cfg["algo_args"],
        harl_cfg["env_args"],
    )

    mmarl_wrapper = OnPolicyBaseRunner(HarlOnPolicyBaseRunner, copy.deepcopy(_minimal_harl_cfg))
    mmarl_runner = mmarl_wrapper.bootstrap()

    assert _on_policy_state_snapshot(mmarl_runner) == _on_policy_state_snapshot(harl_runner)

    mmarl_wrapper.close()
    harl_runner.close()


def test_off_policy_bootstrap_matches_harl_init(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    _minimal_harl_cfg,
):
    _patch_common_bootstrap_deps(monkeypatch, tmp_path)
    _patch_harl_bootstrap_deps(monkeypatch, tmp_path)

    monkeypatch.setitem(off_policy_module.CRITIC_REGISTRY, "dummy_algo", _OffPolicyCriticStub)
    monkeypatch.setattr(off_policy_module, "OffPolicyBufferEP", _OffPolicyBufferStub)
    monkeypatch.setattr(off_policy_module, "OffPolicyBufferFP", _OffPolicyBufferStub)
    monkeypatch.setattr(off_policy_module, "ValueNorm", _ValueNormStub)
    monkeypatch.setattr(off_policy_module, "get_task_name", lambda *_args, **_kwargs: "dummy_task")
    monkeypatch.setitem(off_policy_module.LOGGER_REGISTRY, "dummy_env", lambda *_args, **_kwargs: _LoggerStub())

    monkeypatch.setattr(harl_off_policy_module, "OffPolicyBufferEP", _OffPolicyBufferStub)
    monkeypatch.setattr(harl_off_policy_module, "OffPolicyBufferFP", _OffPolicyBufferStub)
    monkeypatch.setattr(harl_off_policy_module, "ValueNorm", _ValueNormStub)
    monkeypatch.setattr(harl_off_policy_module, "get_task_name", lambda *_args, **_kwargs: "dummy_task")
    monkeypatch.setitem(harl_off_policy_module.LOGGER_REGISTRY, "dummy_env", lambda *_args, **_kwargs: _LoggerStub())

    harl_cfg = copy.deepcopy(_minimal_harl_cfg)
    harl_runner = HarlOffPolicyBaseRunner(
        harl_cfg["args"],
        harl_cfg["algo_args"],
        harl_cfg["env_args"],
    )

    mmarl_wrapper = OffPolicyBaseRunner(HarlOffPolicyBaseRunner, copy.deepcopy(_minimal_harl_cfg))
    mmarl_runner = mmarl_wrapper.bootstrap()

    assert _off_policy_state_snapshot(mmarl_runner) == _off_policy_state_snapshot(harl_runner)

    mmarl_wrapper.close()
    harl_runner.close()
