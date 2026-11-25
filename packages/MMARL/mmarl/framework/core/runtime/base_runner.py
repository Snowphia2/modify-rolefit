"""MMARL 运行时 BaseRunner（编排层）。"""

from __future__ import annotations

import copy
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Type

import numpy as np
import setproctitle
from harl.algorithms.actors import ALGO_REGISTRY
from harl.utils.configs_tools import init_dir, save_config
from harl.utils.envs_tools import (
    get_num_agents,
    make_eval_env,
    make_render_env,
    make_train_env,
    set_seed,
)
from harl.utils.models_tools import init_device

RunnerMode = Literal["train", "eval", "eval_once", "eval_every", "render"]
EvalMode = Literal["standard", "once", "sync"]


class BaseRunner(ABC):
    """MMARL 运行时编排基类。"""

    def __init__(
        self,
        runner_cls: Type[Any],
        harl_cfg: dict[str, Any],
    ) -> None:
        self._runner_cls = runner_cls
        self._harl_cfg = copy.deepcopy(harl_cfg)
        self._runner: Any | None = None
        self._bootstrapped = False
        self._closed = False

        self._args: dict[str, Any] = {}
        self._algo_args: dict[str, Any] = {}
        self._env_args: dict[str, Any] = {}

    @property
    def harl_runner(self) -> Any:
        """返回底层 HARL Runner（必须已 bootstrap）。"""
        if self._runner is None:
            raise RuntimeError("Runner 尚未 bootstrap")
        return self._runner

    def _ensure_harl_runner_built(self) -> Any:
        """
        确保底层 HARL Runner 实例已创建。

        注意：不调用 HARL runner.__init__，初始化逻辑由 MMARL bootstrap hooks 托管。
        """
        if self._runner is None or self._closed:
            self._runner = self._runner_cls.__new__(self._runner_cls)
            self._closed = False
        return self._runner

    def bootstrap(self) -> Any:
        """Bootstrap 阶段：执行统一 hook 链。"""
        if self._bootstrapped and not self._closed:
            return self.harl_runner

        self._args = copy.deepcopy(self._harl_cfg["args"])
        self._algo_args = copy.deepcopy(self._harl_cfg["algo_args"])
        self._env_args = copy.deepcopy(self._harl_cfg["env_args"])

        self._bootstrap()
        self._bootstrapped = True
        self._closed = False
        return self.harl_runner

    def _bootstrap(self) -> None:
        """Bootstrap 总流程。"""
        self._ensure_harl_runner_built()
        self._bootstrap_logger()
        self._bootstrap_seed_device()
        self._bootstrap_dirs_and_snapshot()
        self._bootstrap_process_title()
        self._bootstrap_envs()
        self._bootstrap_actors()
        self._bootstrap_algo_components()
        self._bootstrap_extensions()

    def _bootstrap_logger(self) -> None:
        """初始化 logger。"""
        runner = self.harl_runner
        try:
            from common_logger import get_logger, setup_logger

            log_level = self._env_args.get("log_level", "INFO")
            setup_logger(log_level)
            logger = get_logger(__name__)
        except ImportError:
            logger = logging.getLogger(__name__)
            logger.setLevel(logging.INFO)
            if not logging.getLogger().handlers:
                logging.basicConfig(level=logging.INFO)

        runner.logger = logger

    def _bootstrap_seed_device(self) -> None:
        """初始化 seed/device 和通用运行字段。"""
        runner = self.harl_runner
        runner.args = self._args
        runner.algo_args = self._algo_args
        runner.env_args = self._env_args
        runner.best_eval = None

        runner.state_type = self._env_args.get("state_type", "EP")
        runner.share_param = self._algo_args["algo"]["share_param"]
        runner.fixed_order = self._algo_args["algo"]["fixed_order"]

        set_seed(self._algo_args["seed"])
        runner.device = init_device(self._algo_args["device"])

    def _bootstrap_dirs_and_snapshot(self) -> None:
        """初始化目录与配置快照。"""
        runner = self.harl_runner

        if self._algo_args["render"]["use_render"]:
            return

        logger_args = None
        if "logger" in self._algo_args:
            logger_args = {
                "run_group": self._algo_args["logger"].get("run_group"),
                "experiment_dir": self._algo_args["logger"].get("experiment_dir"),
                "job_type": self._algo_args["logger"].get("job_type", "train"),
            }
            logger_args = {k: v for k, v in logger_args.items() if v is not None}

        runner.run_dir, runner.log_dir, runner.save_dir, runner.writter = init_dir(
            self._args["env"],
            self._env_args,
            self._args["algo"],
            self._args["exp_name"],
            self._algo_args["seed"]["seed"],
            logger_path=self._algo_args["logger"]["log_dir"],
            logger_args=logger_args if logger_args else None,
        )

        if logger_args and "run_group" in logger_args:
            runner.run_group = logger_args["run_group"]
        else:
            runner.run_group = None

        save_config(self._args, self._algo_args, self._env_args, runner.run_dir)

    def _bootstrap_process_title(self) -> None:
        """初始化进程标题。"""
        setproctitle.setproctitle(
            f"{self._args['algo']}-{self._args['env']}-{self._args['exp_name']}"
        )

    def _bootstrap_envs(self) -> None:
        """创建环境资源。"""
        runner = self.harl_runner

        if self._algo_args["render"]["use_render"]:
            n_render_threads = self._algo_args["render"].get("n_render_threads", 1)
            render_episodes = self._algo_args["render"]["render_episodes"]
            if n_render_threads > render_episodes:
                runner.logger.info(
                    "n_render_threads (%d) > render_episodes (%d), 自动调整为 %d",
                    n_render_threads,
                    render_episodes,
                    render_episodes,
                )
                n_render_threads = render_episodes

            (
                runner.envs,
                runner.manual_render,
                runner.manual_expand_dims,
                runner.manual_delay,
                runner.env_num,
            ) = make_render_env(
                self._args["env"],
                self._algo_args["seed"]["seed"],
                self._env_args,
                n_render_threads,
            )
            runner.eval_envs = None
        else:
            runner.envs = make_train_env(
                self._args["env"],
                self._algo_args["seed"]["seed"],
                self._algo_args["train"]["n_rollout_threads"],
                self._env_args,
            )
            runner.eval_envs = (
                make_eval_env(
                    self._args["env"],
                    self._algo_args["seed"]["seed"],
                    self._algo_args["eval"]["n_eval_rollout_threads"],
                    self._env_args,
                )
                if self._algo_args["eval"]["use_eval"]
                else None
            )

        resolved_num_agents = get_num_agents(self._args["env"], self._env_args, runner.envs)
        runner.num_agents = self._resolve_num_agents(resolved_num_agents)

    @abstractmethod
    def _resolve_num_agents(self, resolved_num_agents: int | None) -> int:
        """根据 runner 范式解析 num_agents。"""

    def _bootstrap_actors(self) -> None:
        """创建 actor 资源。"""
        runner = self.harl_runner

        if runner.share_param:
            runner.actor = []
            agent = ALGO_REGISTRY[self._args["algo"]](
                {**self._algo_args["model"], **self._algo_args["algo"]},
                runner.envs.observation_space[0],
                runner.envs.action_space[0],
                device=runner.device,
            )
            runner.actor.append(agent)

            for agent_id in range(1, runner.num_agents):
                assert (
                    runner.envs.observation_space[agent_id]
                    == runner.envs.observation_space[0]
                ), "Agents have heterogeneous observation spaces, parameter sharing is not valid."
                assert (
                    runner.envs.action_space[agent_id] == runner.envs.action_space[0]
                ), "Agents have heterogeneous action spaces, parameter sharing is not valid."
                runner.actor.append(runner.actor[0])
            return

        runner.actor = []
        for agent_id in range(runner.num_agents):
            agent = ALGO_REGISTRY[self._args["algo"]](
                {**self._algo_args["model"], **self._algo_args["algo"]},
                runner.envs.observation_space[agent_id],
                runner.envs.action_space[agent_id],
                device=runner.device,
            )
            runner.actor.append(agent)

    @abstractmethod
    def _bootstrap_algo_components(self) -> None:
        """创建算法组件资源（on/off policy 子类负责实现）。"""

    def _bootstrap_extensions(self) -> None:
        """创建扩展资源（默认 no-op）。"""

    @abstractmethod
    def execute(self, mode: RunnerMode, *args: Any, **kwargs: Any) -> Any:
        """Execute 阶段：按模式分发执行。"""

    @abstractmethod
    def execute_train(self) -> Any:
        """训练执行主循环（由 on/off policy 子类实现）。"""

    def execute_pipeline(self, mode: RunnerMode, *args: Any, **kwargs: Any) -> Any:
        """完整生命周期：Bootstrap -> Execute -> Close。"""
        self.bootstrap()
        try:
            return self.execute(mode, *args, **kwargs)
        finally:
            self.close()

    def _train_apply_linear_lr_decay(self, progress: int, total: int) -> None:
        """统一执行 actor/critic 的线性学习率衰减。"""
        runner = self.harl_runner

        if runner.share_param:
            runner.actor[0].lr_decay(progress, total)
        else:
            for agent_id in range(runner.num_agents):
                runner.actor[agent_id].lr_decay(progress, total)

        runner.critic.lr_decay(progress, total)

    def _train_update_best_and_save(
        self,
        eval_score: float,
        *,
        best_init: float = -1e9 + 7,
        on_new_best_fn: Callable[[float], None] | None = None,
    ) -> bool:
        """统一 best 判定与保存逻辑（reward 越大越好）。"""
        runner = self.harl_runner
        best_eval = runner.best_eval
        if best_eval is None:
            best_eval = best_init

        if eval_score > best_eval:
            if on_new_best_fn is not None:
                on_new_best_fn(eval_score)
            self.save()
            runner.best_eval = eval_score
            return True

        runner.best_eval = best_eval
        return False

    def _train_maybe_eval_and_save(
        self,
        *,
        progress: int,
        eval_interval: int,
        use_eval: bool,
        eval_fn: Callable[[], float] | None = None,
        pre_eval_fn: Callable[[], None] | None = None,
        pre_save_fn: Callable[[], None] | None = None,
        best_init: float = -1e9 + 7,
        on_new_best_fn: Callable[[float], None] | None = None,
    ) -> None:
        """统一处理 train 阶段的 eval/save 触发逻辑。"""
        if eval_interval <= 0 or progress % eval_interval != 0:
            return

        if use_eval:
            if pre_eval_fn is not None:
                pre_eval_fn()
            if eval_fn is None:
                raise ValueError("use_eval=True 时必须提供 eval_fn")
            eval_score = float(eval_fn())
            self._train_update_best_and_save(
                eval_score,
                best_init=best_init,
                on_new_best_fn=on_new_best_fn,
            )
            return

        if pre_save_fn is not None:
            pre_save_fn()
        self.save()

    def evaluate(self, mode: EvalMode, step: int = 0) -> Any:
        """统一评估执行骨架。"""
        runtime = self._eval_init_runtime(mode, step)
        self._eval_on_start(mode, runtime, step)

        while True:
            step_data = self._eval_step_kernel(mode, runtime)
            done_env = self._eval_compute_done_env(mode, runtime, step_data)
            state = self._eval_stats_kernel(
                mode,
                runtime,
                step_data,
                done_env,
                phase="step",
            )
            should_stop = False
            if isinstance(state, dict):
                should_stop = bool(state.get("should_stop", False))
            elif hasattr(state, "should_stop"):
                should_stop = bool(getattr(state, "should_stop"))
            elif isinstance(state, bool):
                should_stop = state

            if should_stop:
                break

            self._eval_on_loop_end(mode, runtime)

        self._eval_on_finish(mode, runtime, step)
        return self._eval_stats_kernel(
            mode,
            runtime,
            step_data=None,
            done_env=None,
            phase="finish",
        )

    @abstractmethod
    def _eval_init_runtime(self, mode: EvalMode, step: int) -> Any:
        """初始化评估 runtime。"""

    @abstractmethod
    def _eval_step_kernel(self, mode: EvalMode, runtime: Any) -> Any:
        """评估单步内核（动作计算 + 环境步进 + runtime 推进）。"""

    def _eval_compute_done_env(
        self,
        mode: EvalMode,
        runtime: Any,
        step_data: Any,
    ) -> np.ndarray:
        """评估 done 聚合逻辑（默认按 env 维度 all）。"""
        if isinstance(step_data, dict) and "eval_dones" in step_data:
            return np.all(np.asarray(step_data["eval_dones"]), axis=1)
        raise KeyError("step_data 中缺少 eval_dones，无法计算 done_env")

    @abstractmethod
    def _eval_stats_kernel(
        self,
        mode: EvalMode,
        runtime: Any,
        step_data: Any | None,
        done_env: np.ndarray | None,
        phase: Literal["step", "finish"],
    ) -> Any:
        """评估统计内核（统计、停止判定、最终汇总）。"""

    def _eval_on_start(self, mode: EvalMode, runtime: Any, step: int) -> None:
        """评估开始回调（默认 no-op）。"""

    def _eval_on_loop_end(self, mode: EvalMode, runtime: Any) -> None:
        """评估每轮循环结束回调（默认 no-op）。"""

    def _eval_on_finish(self, mode: EvalMode, runtime: Any, step: int) -> None:
        """评估结束回调（默认 no-op）。"""

    def execute_render(self, render_mode: str = "human") -> Any:
        """统一渲染执行骨架。"""
        self._render_log_start()
        if self._render_use_parallel():
            return self._render_parallel(render_mode)
        return self._execute_render_serial(render_mode)

    def _execute_render_serial(self, render_mode: str) -> Any:
        """串行渲染骨架。"""
        runtime = self._render_init_runtime(render_mode)
        render_episodes = int(self._algo_args["render"]["render_episodes"])

        for episode_idx in range(render_episodes):
            self._render_on_episode_start(runtime, episode_idx)
            step_idx = 0
            while True:
                step_idx += 1
                step_result = self._render_step(
                    runtime,
                    episode_idx,
                    step_idx,
                    render_mode,
                )
                if self._render_should_stop_episode(
                    runtime,
                    episode_idx,
                    step_idx,
                    step_result,
                ):
                    self._render_on_episode_end(
                        runtime,
                        episode_idx,
                        step_idx,
                        step_result,
                    )
                    break

        return self._render_collect_outputs(runtime, render_mode)

    def _render_log_start(self) -> None:
        """渲染开始日志（默认实现）。"""
        runner = self.harl_runner
        if hasattr(runner, "logger") and hasattr(runner.logger, "info"):
            runner.logger.info("start rendering")

    def _render_use_parallel(self) -> bool:
        """是否使用并行渲染。"""
        runner = self.harl_runner
        return bool(
            getattr(runner, "env_num", 1) > 1
            and not getattr(runner, "manual_expand_dims", False)
        )

    def _render_parallel(self, render_mode: str) -> Any:
        """并行渲染默认实现（默认回退到串行）。"""
        runner = self.harl_runner
        if hasattr(runner, "logger") and hasattr(runner.logger, "warning"):
            runner.logger.warning("当前 Runner 未实现并行渲染，回退串行执行")
        return self._execute_render_serial(render_mode)

    @abstractmethod
    def _render_init_runtime(self, render_mode: str) -> Any:
        """初始化渲染 runtime。"""

    def _render_on_episode_start(self, runtime: Any, episode_idx: int) -> None:
        """渲染 episode 开始回调（默认 no-op）。"""

    @abstractmethod
    def _render_step(
        self,
        runtime: Any,
        episode_idx: int,
        step_idx: int,
        render_mode: str,
    ) -> Any:
        """渲染单步内核（动作计算 + 环境步进 + runtime 推进）。"""

    def _render_should_stop_episode(
        self,
        runtime: Any,
        episode_idx: int,
        step_idx: int,
        step_result: Any,
    ) -> bool:
        """渲染 episode 停止判定（默认按 done 聚合）。"""
        if isinstance(step_result, dict):
            if "done" in step_result:
                return bool(step_result["done"])
            if "done_env" in step_result:
                return bool(np.all(np.asarray(step_result["done_env"])))
            if "done_flags" in step_result:
                return bool(all(bool(flag) for flag in step_result["done_flags"]))
        if isinstance(step_result, np.ndarray):
            return bool(np.all(step_result))
        if isinstance(step_result, bool):
            return step_result
        raise KeyError("step_result 中缺少 done 信息，无法判定 episode 结束")

    def _render_on_episode_end(
        self,
        runtime: Any,
        episode_idx: int,
        step_idx: int,
        step_result: Any,
    ) -> None:
        """渲染 episode 结束回调（默认 no-op）。"""

    @abstractmethod
    def _render_collect_outputs(self, runtime: Any, render_mode: str) -> Any:
        """渲染输出汇总（frames/rewards/extras）。"""

    def close(self) -> None:
        """Close 阶段：释放底层 Runner 资源。"""
        if self._runner is None or self._closed:
            return
        if hasattr(self._runner, "close"):
            self._runner.close()
        self._bootstrapped = False
        self._closed = True

    def run(self) -> Any:
        self.bootstrap()
        return self.execute("train")

    def eval(self, step: int = 0) -> Any:
        self.bootstrap()
        return self.evaluate("standard", step=step)

    def eval_once(self, step: int = 0) -> Any:
        self.bootstrap()
        return self.evaluate("once", step=step)

    def eval_every_thread_sync(self, step: int = 0) -> Any:
        self.bootstrap()
        return self.evaluate("sync", step=step)

    def render(self, render_mode: str = "human") -> Any:
        self.bootstrap()
        return self.execute("render", render_mode=render_mode)

    def set_render_collector(self, collector: Any) -> None:
        """设置 render collector（统一入口）。"""
        self.bootstrap()
        setattr(self.harl_runner, "_render_collector", collector)

    def save(self) -> Any:
        self.bootstrap()
        if not hasattr(self.harl_runner, "save"):
            raise AttributeError("底层 Runner 不支持 save()")
        return self.harl_runner.save()

    def save_checkpoint(self, destination: str | Path) -> Any:
        """保存到指定位置；相对路径以默认模型目录为基准，不改变后续保存位置。"""
        self.bootstrap()
        runner = self.harl_runner
        original = runner.save_dir
        folder = Path(destination)
        if not folder.is_absolute():
            folder = Path(original) / folder
        folder.mkdir(parents=True, exist_ok=True)
        try:
            runner.save_dir = folder
            return runner.save()
        finally:
            runner.save_dir = original

    def restore(self) -> Any:
        self.bootstrap()
        if not hasattr(self.harl_runner, "restore"):
            raise AttributeError("底层 Runner 不支持 restore()")
        return self.harl_runner.restore()

    def __getattr__(self, name: str) -> Any:
        """透明代理到底层 Runner。"""
        if name.startswith("_"):
            raise AttributeError(name)
        runner = self.bootstrap()
        return getattr(runner, name)


def create_policy_base_runner(
    runner_cls: Type[Any],
    harl_cfg: dict[str, Any],
) -> BaseRunner:
    """根据 HARL Runner 类型创建 MMARL On/Off Policy BaseRunner 包装器。"""
    from mmarl.framework.core.runtime.off_policy_base_runner import OffPolicyBaseRunner
    from mmarl.framework.core.runtime.on_policy_base_runner import OnPolicyBaseRunner

    runner_name = runner_cls.__name__

    if runner_name.startswith("OnPolicy"):
        return OnPolicyBaseRunner(runner_cls, harl_cfg)
    if runner_name.startswith("OffPolicy"):
        return OffPolicyBaseRunner(runner_cls, harl_cfg)
    raise ValueError(f"不支持的 Runner 类型: {runner_name}")
