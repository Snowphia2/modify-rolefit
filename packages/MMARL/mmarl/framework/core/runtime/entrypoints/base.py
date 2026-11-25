"""
Entrypoint 基类：定义实验入口的标准模板

设计原则：
- BaseEntrypoint: 负责读取配置、转换为 runner 需要的格式、传递给 runner
- Runner 自己负责构建环境（通过 make_train_env/make_eval_env/make_render_env）
- 每个 Experiment 目录下的 Entrypoint.py 只需要定义一个极薄的子类
- 所有 Experiment 共享同一套入口逻辑，避免重复代码
"""

import argparse
import atexit
import inspect
import json
from abc import ABC
from pathlib import Path
from typing import Any, Literal, TYPE_CHECKING
from dataclasses import asdict

if TYPE_CHECKING:
    from mmarl.framework.core.configs.configs import ExperimentConfig, MetricDefinition

from mmarl.framework.core.env.plugins.core.overrides.override import load_overrides
from mmarl.framework.core.runtime.base_runner import create_policy_base_runner
from common_logger import get_logger

logger = get_logger(__name__)


class BaseEntrypoint(ABC):
    """
    Entrypoint 基类

    职责：
    - 读取配置（ExperimentConfig）
    - 转换为 runner 需要的格式（args, algo_args, env_args）
    - 从 RUNNER_REGISTRY 获取 runner 类并实例化
    - 调用 runner.run()/eval()/render()

    Runner 会在 __init__ 中自己调用 make_train_env/make_eval_env/make_render_env 来构建环境。
    """

    def __init__(self, experiment: "ExperimentConfig"):
        """
        初始化 Entrypoint

        :param experiment: 实验配置对象
        """
        self.experiment = experiment
        self._runner: Any | None = None
        self._wandb_initialized: bool = False
        self._mnemonic: str | None = None

        # 新架构支持：从 CustomizedEnv.run() 传入的目录路径
        self._new_arch_results_dir: Path | None = None
        self._new_arch_logs_dir: Path | None = None
        self._snapshot_results_dir: Path | None = None

        # ✨ 新架构支持：从 CustomizedEnv.run() 传入的 run_group（确保时间戳一致）
        self._run_group: str | None = None

        # 加载 overrides（如果存在）
        self._load_overrides()

        # 注册清理函数
        atexit.register(self._cleanup)

    def _load_overrides(self) -> None:
        """
        加载实验目录下的 overrides

        自动检测 Entrypoint 子类所在的目录，查找 overrides/ 子目录并加载。
        """
        # 方法1：通过 inspect 获取子类文件位置
        try:
            # 获取当前实例的类
            cls = self.__class__
            # 获取类定义的文件
            cls_file = inspect.getfile(cls)
            entrypoint_file = Path(cls_file).resolve()
            # 如果文件在框架目录中，跳过
            if "mmarl/framework" in str(entrypoint_file):
                # 方法2：尝试从当前工作目录查找
                cwd = Path.cwd()
                overrides_dir = cwd / "overrides"
                if overrides_dir.exists():
                    load_overrides(overrides_dir)
                return

            experiment_dir = entrypoint_file.parent
            overrides_dir = experiment_dir / "overrides"
            load_overrides(overrides_dir)
            return
        except (TypeError, OSError):
            pass

        # 方法2：从当前工作目录查找
        cwd = Path.cwd()
        overrides_dir = cwd / "overrides"
        if overrides_dir.exists():
            load_overrides(overrides_dir)

    def _to_harl_config(self, mode: str, exp_name: str = "default") -> dict[str, Any]:
        """
        将 ExperimentConfig 转换为 runner 需要的配置格式

        :param mode: 运行模式（"train"/"eval"/"render"）
        :param exp_name: 实验名称
        :return: 包含 args, algo_args, env_args 的字典
        """
        import copy

        # 1. 准备原始配置
        raw_env_cfg = self.experiment.env_cfg

        # 2. 计算 Train 配置 (应用 playbook_specs)
        train_env_cfg = copy.deepcopy(raw_env_cfg)
        if train_env_cfg.playbook_specs:
            for playbook_spec in train_env_cfg.playbook_specs:
                playbook = playbook_spec.build()
                train_env_cfg = playbook.apply_config_override(train_env_cfg)

        # 3. 计算 Eval 配置 (应用 eval_playbook_specs)
        eval_env_cfg = None
        logger.debug(
            "mode=%s, raw_env_cfg.eval_playbook_specs=%s",
            mode,
            raw_env_cfg.eval_playbook_specs,
        )
        if raw_env_cfg.eval_playbook_specs is not None:
            logger.debug("✓ eval_playbook_specs 不为 None，开始处理")
            eval_env_cfg = copy.deepcopy(raw_env_cfg)

            # ✅ 关键修复：将 eval_playbook_specs 复制到 playbook_specs
            # 这样 make_train_env 也能拿到正确的 playbook（即使 runner 会同时创建 train_envs）
            eval_env_cfg.playbook_specs = raw_env_cfg.eval_playbook_specs

            # 使用 eval_playbook_specs
            if raw_env_cfg.eval_playbook_specs:
                logger.debug(
                    "✓ eval_playbook_specs 有内容，共 %d 个",
                    len(raw_env_cfg.eval_playbook_specs),
                )
                for playbook_spec in raw_env_cfg.eval_playbook_specs:
                    playbook = playbook_spec.build()
                    eval_env_cfg = playbook.apply_config_override(eval_env_cfg)
        else:
            logger.debug("✗ eval_playbook_specs 为 None！")

        # 4. 根据 mode 选择使用哪个配置
        # eval/render/eval_every 模式优先使用 eval_env_cfg（如果存在），否则使用 train_env_cfg
        if mode in ("eval", "render", "eval_every") and eval_env_cfg is not None:
            active_env_cfg = eval_env_cfg
        else:
            active_env_cfg = train_env_cfg

        # 5. 转换为 HARL 格式
        logger.debug("algo_cfg=%s", self.experiment.algo_cfg)
        logger.debug("algo_cfg type=%s", type(self.experiment.algo_cfg))
        algo_args = asdict(self.experiment.algo_cfg)
        logger.debug("algo_args keys: %s", list(algo_args.keys()))
        if "algo" in algo_args:
            logger.debug("algo_args['algo'] keys: %s", list(algo_args["algo"].keys()))
            logger.debug(
                "polyak in algo_args['algo']: %s", "polyak" in algo_args["algo"]
            )
        logger.debug("active_env_cfg=%s", active_env_cfg)
        env_args = active_env_cfg.to_harl_env_args()

        # 6. 同步 episode_length（如果 algo_args 中定义了该字段）
        if "train" in algo_args and "episode_length" in algo_args["train"]:
            if algo_args["train"]["episode_length"] is not None:
                episode_length = active_env_cfg.get_episode_length()
                algo_args["train"]["episode_length"] = episode_length

        # 在 env_args 中添加 MMARL 相关信息，以便 make_train_env 能够使用 MMARL 环境
        if self.experiment.env_id.interface_factory is not None:
            env_args["_use_mmarl_env"] = True
            env_args["_mmarl_env_id"] = self.experiment.env_id

            # 注入当前使用的配置
            env_args["_mmarl_env_cfg"] = active_env_cfg
            env_args["_mmarl_playbook_specs"] = active_env_cfg.playbook_specs
            env_args["_mmarl_metric_cfgs"] = active_env_cfg.metric_cfgs
            env_args["_mmarl_summary_specs"] = active_env_cfg.summary_specs

            # 注入 Eval 配置 (如果有，用于 eval 模式)
            if eval_env_cfg is not None:
                logger.debug("✓ 注入 eval 配置到 env_args")
                logger.debug(
                    "_mmarl_eval_playbook_specs=%s",
                    raw_env_cfg.eval_playbook_specs,
                )
                env_args["_mmarl_eval_env_cfg"] = eval_env_cfg
                env_args["_mmarl_eval_playbook_specs"] = raw_env_cfg.eval_playbook_specs
            else:
                logger.debug("✗ eval_env_cfg 为 None，未注入 eval 配置")

        args = {
            "env": self.experiment.env_id.harl_name,
            "algo": self.experiment.algo_id.harl_name,
            "exp_name": exp_name,
        }

        # 根据 mode 设置 use_render 标志
        if mode == "render":
            if "render" not in algo_args:
                algo_args["render"] = {}
            algo_args["render"]["use_render"] = True

        # ✨ 生成 run_group
        run_group = self._generate_run_group(mode)

        # ✨ 注入到 algo_args（供 init_dir 使用）
        if "logger" not in algo_args:
            algo_args["logger"] = {}
        algo_args["logger"]["run_group"] = run_group

        # ═══════════════════════════════════════════════════════════════
        # experiment_dir 应该是基础 results 目录（不包含 run_group）
        # HARL 会拼接：experiment_dir / run_group / job_type / "result"
        # ═══════════════════════════════════════════════════════════════
        if (
            hasattr(self, "_snapshot_results_dir")
            and self._snapshot_results_dir is not None
        ):
            # 新架构：使用快照管理器的基础 results 目录
            algo_args["logger"]["experiment_dir"] = str(self._snapshot_results_dir)
        else:
            # 旧逻辑：向后兼容
            algo_args["logger"]["experiment_dir"] = str(
                self._setup_results_dir().parent
            )

        algo_args["logger"]["job_type"] = mode  # train/eval/render

        return {
            "args": args,
            "algo_args": algo_args,
            "env_args": env_args,
        }

    def _setup_results_dir(self) -> Path:
        """
        设置 results 目录

        逻辑：
        1. 如果设置了 _new_arch_results_dir（新架构），使用它
        2. 否则，使用旧逻辑（向后兼容）

        :return: results 目录路径
        """
        # 新架构：使用从 CustomizedEnv.run() 传入的目录
        if (
            hasattr(self, "_new_arch_results_dir")
            and self._new_arch_results_dir is not None
        ):
            self._new_arch_results_dir.mkdir(parents=True, exist_ok=True)
            return self._new_arch_results_dir

        # 旧逻辑（向后兼容）
        try:
            # 获取子类文件路径
            cls = self.__class__
            cls_file = inspect.getfile(cls)
            entrypoint_file = Path(cls_file).resolve()

            # 如果文件在框架目录中，回退到旧逻辑
            if "mmarl/framework" in str(entrypoint_file):
                results_dir = Path("results")
                results_dir.mkdir(exist_ok=True)
                return results_dir

            # Entrypoint 所在目录就是 experiment_dir
            experiment_dir = entrypoint_file.parent

            # 创建 results 目录
            results_dir = experiment_dir / "results"
            results_dir.mkdir(parents=True, exist_ok=True)
            return results_dir
        except (TypeError, OSError):
            # 回退到旧逻辑
            results_dir = Path("results")
            results_dir.mkdir(exist_ok=True)
            return results_dir

    def _generate_run_group(self, mode: str) -> str:
        """
        生成 run_group 路径

        格式：YYMMDD/HHmm/ss-mmm-{env_name}
        例如：251231/1116/21-252-pettingzoo_mw

        :param mode: 运行模式（train/eval/render）
        :return: run_group 路径字符串
        """
        # ✨ 如果从 CustomizedEnv.run() 传入，优先使用（确保时间戳一致）
        if self._run_group is not None:
            return self._run_group

        run_group_cfg = self.experiment.run_group

        # 如果手动指定，直接返回
        if run_group_cfg.manual_path is not None:
            return run_group_cfg.manual_path

        # ✨ 使用工具函数生成
        from mmarl.framework.core.runtime.plugins.core.path_utils.path_utils import generate_run_group

        return generate_run_group(self.experiment.env_id)

    def _generate_run_name(self, mnemonic: str | None = None) -> str:
        """
        生成 wandb run name

        格式：MMDD-hhmm-ss-mmm-env[-mnemonic]
        例如：1217-1530-42-158-pettingzoo_mw-my_exp_v1

        :param mnemonic: 助记词（可选）
        :return: run name 字符串
        """
        # ════════════════════════════════════════════════════════════════
        # 如果 run_group 已设置，从中提取时间戳（确保与 group name 一致）
        # run_group 格式：YYMMDD/HHmm/ss-mmm-{env_name}
        # 例如：260104/1127/37-648-pettingzoo_mw
        # ════════════════════════════════════════════════════════════════
        if self._run_group is not None:
            parts = self._run_group.split("/")
            # 检查是否是标准格式 YYMMDD/HHmm/ss-mmm-env_name
            # 标准格式: parts[0] 是 6 位数字, parts[1] 是 4 位数字, parts[2] 包含 "-"
            is_standard_format = (
                len(parts) >= 3
                and len(parts[0]) == 6
                and parts[0].isdigit()
                and len(parts[1]) == 4
                and parts[1].isdigit()
                and "-" in parts[2]
            )

            if is_standard_format:
                date_part = parts[0][2:6]  # YYMMDD -> MMDD
                time_part = parts[1]  # HHmm
                ss_mmm_env = parts[2].split("-", 2)  # ss, mmm, env_name
                ss = ss_mmm_env[0]
                ms = ss_mmm_env[1] if len(ss_mmm_env) > 1 else "000"
                env_name = (
                    ss_mmm_env[2]
                    if len(ss_mmm_env) > 2
                    else self.experiment.env_id.value
                )
                base_name = f"{date_part}-{time_part}-{ss}-{ms}-{env_name}"
            else:
                # 非标准格式（如 manual_path）：使用最后一部分作为名称
                base_name = parts[-1]
        else:
            # ════════════════════════════════════════════════════════════════
            # 原有逻辑：独立生成时间戳（向后兼容）
            # ════════════════════════════════════════════════════════════════
            import time

            now = time.localtime()
            current_time = time.time()

            date_part = time.strftime("%m%d", now)  # 月日
            time_part = time.strftime("%H%M", now)  # 时分
            ss = time.strftime("%S", now)  # 秒
            ms = str(int(current_time * 1000) % 1000).zfill(3)  # 毫秒
            env_name = self.experiment.env_id.value
            base_name = f"{date_part}-{time_part}-{ss}-{ms}-{env_name}"

        # 追加 mnemonic
        if mnemonic:
            return f"{base_name}-{mnemonic}"
        return base_name

    def _build_runner(self, mode: str, exp_name: str = "default") -> Any:
        """
        构造 runner 实例

        Runner 会在 __init__ 中自己调用 make_train_env/make_eval_env/make_render_env 来构建环境。

        :param mode: 运行模式
        :param exp_name: 实验名称
        :return: Runner 实例
        """
        if self._runner is None:
            # 转换为 runner 需要的配置格式
            harl_cfg = self._to_harl_config(mode, exp_name)

            # 从 algo_id 获取 runner 类
            runner_cls = self.experiment.algo_id.runner_cls

            # 通过 MMARL BaseRunner 架构包装 HARL runner
            self._runner = self.create_runner(runner_cls, harl_cfg)
        return self._runner

    def create_runner(self, runner_cls: type[Any], harl_cfg: dict[str, Any]) -> Any:
        """运行器装配扩展点；在 bootstrap 前选择实现，不替换已构建的内部对象。"""
        return create_policy_base_runner(runner_cls, harl_cfg)

    def _collect_metric_definitions(self) -> list["MetricDefinition"]:
        """
        从 env_cfg 的 metric_cfgs 自动推断 wandb 指标定义

        逻辑：
        1. 遍历 env_cfg.metric_cfgs
        2. 获取优先级：MetricSpec.wandb_summary > impl_id 对应类的 wandb_summary > "last"
        3. 生成 MetricDefinition，name 格式为 "{prefix}{metric_name}"
        4. 与手动配置的 metric_definitions 合并（手动配置补充未定义的）

        :return: Wandb 指标定义列表
        """
        from mmarl.framework.core.configs.configs import MetricDefinition, WandbConfig
        from mmarl.framework.core.env.plugins.core.metrics import METRIC_REGISTRY, WandbSummaryType

        if self.experiment.wandb is None:
            return []

        wandb_cfg: WandbConfig = self.experiment.wandb
        env_cfg = self.experiment.env_cfg

        # 1. 从 metric_cfgs 自动推断
        auto_definitions: dict[str, MetricDefinition] = {}
        for metric_spec in env_cfg.metric_cfgs:
            # 优先级：MetricSpec.wandb_summary > impl_id 对应类的 wandb_summary > WandbSummaryType.LAST
            summary: WandbSummaryType = WandbSummaryType.LAST
            if metric_spec.wandb_summary is not None:
                summary = metric_spec.wandb_summary
            else:
                # BaseMetric 已定义 wandb_summary 默认值，从注册表获取类并访问
                cls = METRIC_REGISTRY[metric_spec.impl_id]
                cls_summary = getattr(cls, "wandb_summary", None)
                if cls_summary is not None:
                    summary = cls_summary

            # 生成指标名称（添加前缀）
            metric_name = f"{wandb_cfg.metric_prefix}{metric_spec.name}"
            auto_definitions[metric_name] = MetricDefinition(
                name=metric_name, summary=summary.value
            )

        # 2. 与手动配置合并（手动配置补充未定义的）
        manual_definitions: dict[str, MetricDefinition] = {
            md.name: md for md in wandb_cfg.metric_definitions
        }

        # 合并：手动配置优先，自动推断补充
        result: dict[str, MetricDefinition] = {}
        result.update(auto_definitions)
        result.update(manual_definitions)

        return list(result.values())

    def _compute_log_dir(self, mode: str) -> str:
        """
        预先计算 log_dir 路径（在 Runner 创建之前）

        :param mode: 运行模式
        :return: log_dir 路径
        """
        results_dir = self._setup_results_dir()
        run_group = self._generate_run_group(mode)

        log_dir = results_dir / run_group / mode / "logs"
        return str(log_dir)

    def _init_wandb_before_runner(
        self, mode: str, exp_name: str, results_dir: Path, mnemonic: str | None = None
    ) -> None:
        """
        在 Runner 创建之前初始化 wandb（提前 patch tensorboard）

        :param mode: 运行模式
        :param exp_name: 实验名称
        :param results_dir: 结果目录
        :param mnemonic: 助记词（可选）
        """
        if self.experiment.wandb is None or not self.experiment.wandb.enabled:
            return

        import wandb
        from mmarl.framework.core.configs.configs import WandbConfig

        wandb_cfg: WandbConfig = self.experiment.wandb

        # ✨ 关键：在创建 Runner（即 SummaryWriter）之前 patch tensorboard
        if wandb_cfg.sync_tensorboard:
            # 预先计算 log_dir
            log_dir = self._compute_log_dir(mode)
            wandb.tensorboard.patch(root_logdir=log_dir)  # type: ignore

        # 生成 run_group（用于 wandb group）
        # ✨ 优先使用用户配置的 group
        if wandb_cfg.group and wandb_cfg.group != "default":
            run_group = wandb_cfg.group
        else:
            run_group = self._generate_run_group(mode)

        # 生成 run name（用户配置优先）
        run_name = (
            wandb_cfg.name if wandb_cfg.name else self._generate_run_name(mnemonic)
        )

        # 准备 tags
        tags = list(wandb_cfg.tags)
        tags.append(self.experiment.env_id.harl_name)
        tags.append(self.experiment.algo_id.harl_name)

        # 准备 config
        harl_cfg = self._to_harl_config(mode, exp_name)
        config = {
            "original": {
                "env_id": self.experiment.env_id.harl_name,
                "algo_id": self.experiment.algo_id.harl_name,
                "exp_name": exp_name,
            },
            "algo": harl_cfg["algo_args"],
            "env": harl_cfg["env_args"],
        }

        # 初始化 wandb
        wandb.init(
            project=wandb_cfg.project,
            config=config,
            sync_tensorboard=wandb_cfg.sync_tensorboard,
            group=run_group,
            job_type=mode,
            name=run_name,
            tags=tags,
        )

        self._wandb_initialized = True

        # 定义指标
        metric_definitions = self._collect_metric_definitions()
        for md in metric_definitions:
            wandb.define_metric(md.name, summary=md.summary)

    def _init_wandb(
        self, exp_name: str, job_type: str = "train", mnemonic: str | None = None
    ) -> None:
        """
        初始化 Wandb

        :param exp_name: 实验名称
        :param job_type: Wandb job 类型（"train"/"eval"/"render"），默认为 "train"
        :param mnemonic: 助记词（可选）
        """
        if self.experiment.wandb is None or not self.experiment.wandb.enabled:
            return

        if self._runner is None:
            raise RuntimeError("Runner 未初始化，请先调用 _build_runner")

        import wandb
        from mmarl.framework.core.configs.configs import WandbConfig

        wandb_cfg: WandbConfig = self.experiment.wandb

        # 1. Patch tensorboard（如果尚未在 _init_wandb_before_runner 中调用）
        if wandb_cfg.sync_tensorboard and self._runner is not None:
            # 注意：在新流程中，patch 已在 Runner 创建前调用
            # 这里保留是为了向后兼容（如果 _init_wandb_before_runner 未被调用）
            pass

        # 2. 准备 tags（自动添加 env_id 和 algo_id）
        tags = list(wandb_cfg.tags)
        tags.append(self.experiment.env_id.harl_name)
        tags.append(self.experiment.algo_id.harl_name)

        # 3. 准备 config（根据 job_type 选择 mode）
        mode = job_type if job_type in ["train", "eval", "render"] else "train"
        harl_cfg = self._to_harl_config(mode, exp_name)
        config = {
            "original": {
                "env_id": self.experiment.env_id.harl_name,
                "algo_id": self.experiment.algo_id.harl_name,
                "exp_name": exp_name,
            },
            "algo": harl_cfg["algo_args"],
            "env": harl_cfg["env_args"],
        }

        # ✨ 使用 run_group 作为 wandb group
        # 优先级：用户配置 > runner 中已设置 > algo_args > 自动生成
        if wandb_cfg.group and wandb_cfg.group != "default":
            run_group = wandb_cfg.group
        else:
            run_group = getattr(self._runner, "run_group", None)
            if run_group is None:
                run_group = harl_cfg["algo_args"].get("logger", {}).get("run_group")
            if run_group is None:
                # 回退：生成 run_group
                run_group = self._generate_run_group(mode)

        # 生成 run name（用户配置优先）
        run_name = (
            wandb_cfg.name if wandb_cfg.name else self._generate_run_name(mnemonic)
        )

        # 4. 初始化 wandb
        wandb.init(
            project=wandb_cfg.project,
            config=config,
            sync_tensorboard=wandb_cfg.sync_tensorboard,
            group=run_group,  # ✨ run_group 路径
            job_type=job_type,  # train/eval/render
            name=run_name,
            tags=tags,
        )

        # 5. 定义指标
        metric_definitions = self._collect_metric_definitions()
        for md in metric_definitions:
            wandb.define_metric(md.name, summary=md.summary)

        self._wandb_initialized = True

    def _collect_eval_metrics(self) -> dict[str, float] | None:
        """
        收集 eval 环境的 metric 结果

        从 runner.eval_envs 中收集所有环境的 metric 结果，合并后返回平均值字典。

        :return: 合并后的 metrics 字典（键为 metric 名称，值为平均值），如果无法收集则返回 None
        """
        if self._runner is None:
            return None

        # 检查是否有 eval_envs
        if not hasattr(self._runner, "eval_envs") or self._runner.eval_envs is None:
            return None

        import numpy as np
        from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase

        # 收集所有环境的 metric 结果
        all_metrics: list[dict[str, Any]] = []
        eval_envs = self._runner.eval_envs

        # 优先使用 get_metrics() 方法（支持 ShareSubprocVecEnv 的 IPC 调用）
        if hasattr(eval_envs, "get_metrics"):
            metrics_list = eval_envs.get_metrics()
            for metrics in metrics_list:
                if metrics:
                    all_metrics.append(metrics)
        # 回退：检查 eval_envs 是否有 envs 属性（ShareDummyVecEnv 的情况）
        elif hasattr(eval_envs, "envs"):
            for env in eval_envs.envs:
                # 检查是否是 MMARLEnvInterfaceWithPluginsBase
                if isinstance(env, MMARLEnvInterfaceWithPluginsBase):
                    metrics = env.get_metrics_results()
                    if metrics:
                        all_metrics.append(metrics)
        else:
            # 如果不是 VecEnv，直接检查是否是 MMARLEnvInterfaceWithPluginsBase
            if isinstance(eval_envs, MMARLEnvInterfaceWithPluginsBase):
                metrics = eval_envs.get_metrics_results()
                if metrics:
                    all_metrics.append(metrics)

        if not all_metrics:
            return None

        # 合并所有环境的 metric 结果（取平均值）
        merged_metrics: dict[str, Any] = {}
        for metrics_dict in all_metrics:
            for key, value in metrics_dict.items():
                if key not in merged_metrics:
                    merged_metrics[key] = []
                # 如果 value 是标量，转换为列表
                if isinstance(value, (int, float)):
                    merged_metrics[key].append(float(value))
                elif isinstance(value, (list, np.ndarray)):
                    merged_metrics[key].extend(
                        [float(v) for v in value]
                        if isinstance(value, np.ndarray)
                        else value
                    )
                else:
                    merged_metrics[key].append(value)

        # 计算平均值
        avg_metrics: dict[str, float] = {}
        for key, values in merged_metrics.items():
            if values:
                # 计算平均值（只处理数值类型）
                if all(isinstance(v, (int, float)) for v in values):
                    avg_value = float(np.mean(values))
                    avg_metrics[key] = avg_value

        return avg_metrics if avg_metrics else None

    def _log_eval_metrics(self) -> None:
        """
        收集 eval 环境的 metric 结果并 log 到 wandb

        从 runner.eval_envs 中收集所有环境的 metric 结果，合并后 log 到 wandb。
        """
        if not self._wandb_initialized:
            return

        # 收集 metrics
        avg_metrics = self._collect_eval_metrics()
        if not avg_metrics:
            return

        import wandb
        from mmarl.framework.core.configs.configs import WandbConfig

        wandb_cfg: WandbConfig | None = self.experiment.wandb
        metric_prefix = wandb_cfg.metric_prefix if wandb_cfg else ""

        # 添加前缀并 log 到 wandb
        wandb_metrics: dict[str, float] = {}
        for key, value in avg_metrics.items():
            wandb_key = f"{metric_prefix}{key}" if metric_prefix else key
            wandb_metrics[wandb_key] = value

        if wandb_metrics:
            wandb.log(wandb_metrics)

    def _collect_eval_metrics_per_thread_all_episodes(
        self,
    ) -> tuple[list[dict[str, float | None]], dict[str, float]] | None:
        """
        收集每个 thread 的所有 episode 的 metrics（用于 eval 模式）

        与 _collect_eval_metrics_per_thread() 的区别：
        - 原方法：只收集第一个 episode 的数据
        - 本方法：收集所有 episode 的数据（计算平均值）

        :return: (per_thread_metrics, avg_metrics) 元组
            - per_thread_metrics: 每个 thread 的 metrics 列表（每个元素是一个 dict）
            - avg_metrics: 所有 threads 的平均值
            如果无法收集则返回 None
        """
        if self._runner is None:
            return None

        # 检查是否有 eval_envs
        if not hasattr(self._runner, "eval_envs") or self._runner.eval_envs is None:
            return None

        from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase
        import numpy as np

        # 获取 n_eval_rollout_threads（每个 thread 对应一个环境）
        n_threads = getattr(
            getattr(self.experiment.algo_cfg, "eval", None),
            "n_eval_rollout_threads",
            1,
        )

        # 收集所有环境的 metric 结果
        all_metrics: list[dict[str, float]] = []
        eval_envs = self._runner.eval_envs

        # 优先使用 get_metrics() 方法（支持 ShareSubprocVecEnv 的 IPC 调用）
        if hasattr(eval_envs, "get_metrics"):
            metrics_list = eval_envs.get_metrics()
            # 只保留前 n_threads 个环境的数据
            for i, metrics in enumerate(metrics_list[:n_threads]):
                # 对于每个 metric，如果是列表则计算平均值，否则直接使用
                filtered_metrics: dict[str, float] = {}
                if metrics:
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            filtered_metrics[key] = float(value)
                        elif isinstance(value, (list, np.ndarray)):
                            # 计算所有 episode 的平均值
                            if len(value) > 0:
                                filtered_metrics[key] = float(np.mean(value))
                        else:
                            # 跳过非数值类型
                            continue
                # 即使 filtered_metrics 为空，也添加到 all_metrics（后续会统一 keys）
                all_metrics.append(filtered_metrics)
        # 回退：检查 eval_envs 是否有 envs 属性（ShareDummyVecEnv 的情况）
        elif hasattr(eval_envs, "envs"):
            # 只处理前 n_threads 个环境
            for env in eval_envs.envs[:n_threads]:
                # 检查是否是 MMARLEnvInterfaceWithPluginsBase
                if isinstance(env, MMARLEnvInterfaceWithPluginsBase):
                    metrics = env.get_metrics_results()
                    if metrics:
                        # 对于每个 metric，如果是列表则计算平均值，否则直接使用
                        filtered_metrics: dict[str, float] = {}
                        for key, value in metrics.items():
                            if isinstance(value, (int, float)):
                                filtered_metrics[key] = float(value)
                            elif isinstance(value, (list, np.ndarray)):
                                # 计算所有 episode 的平均值
                                if len(value) > 0:
                                    filtered_metrics[key] = float(np.mean(value))
                            else:
                                # 跳过非数值类型
                                continue
                        if filtered_metrics:
                            all_metrics.append(filtered_metrics)
        else:
            # 如果不是 VecEnv，直接检查是否是 MMARLEnvInterfaceWithPluginsBase
            if isinstance(eval_envs, MMARLEnvInterfaceWithPluginsBase):
                metrics = eval_envs.get_metrics_results()
                if metrics:
                    # 对于每个 metric，如果是列表则计算平均值，否则直接使用
                    filtered_metrics: dict[str, float] = {}
                    for key, value in metrics.items():
                        if isinstance(value, (int, float)):
                            filtered_metrics[key] = float(value)
                        elif isinstance(value, (list, np.ndarray)):
                            # 计算所有 episode 的平均值
                            if len(value) > 0:
                                filtered_metrics[key] = float(np.mean(value))
                        else:
                            # 跳过非数值类型
                            continue
                    if filtered_metrics:
                        all_metrics.append(filtered_metrics)

        if not all_metrics:
            return None

        # ═══════════════════════════════════════════════════════════════
        # 统一所有 thread 的 metrics keys（确保每个 thread 都有相同的 keys）
        # ═══════════════════════════════════════════════════════════════
        # 收集所有可能的 metric keys（从所有 thread 中）
        all_keys: set[str] = set()
        for metrics_dict in all_metrics:
            all_keys.update(metrics_dict.keys())

        # 确保每个 thread 的 metrics 字典都包含所有 keys
        # 如果某个 thread 缺少某个 key，则设置为 None（在输出时显示为 "-"）
        normalized_metrics: list[dict[str, float | None]] = []
        for metrics_dict in all_metrics:
            normalized_dict: dict[str, float | None] = {}
            for key in all_keys:
                normalized_dict[key] = metrics_dict.get(key)  # 如果不存在则为 None
            normalized_metrics.append(normalized_dict)

        # 合并所有环境的 metric 结果（取平均值，只统计非 None 的值）
        merged_metrics: dict[str, list[float]] = {}
        for metrics_dict in normalized_metrics:
            for key, value in metrics_dict.items():
                if value is not None:
                    if key not in merged_metrics:
                        merged_metrics[key] = []
                    # value 已经是标量（经过过滤）
                    if isinstance(value, (int, float)):
                        merged_metrics[key].append(float(value))

        # 计算平均值（只统计有值的 thread）
        avg_metrics: dict[str, float] = {}
        for key, values in merged_metrics.items():
            if values:
                # 计算平均值（只处理数值类型）
                if all(isinstance(v, (int, float)) for v in values):
                    avg_value = float(np.mean(values))
                    avg_metrics[key] = avg_value

        if not avg_metrics:
            return None

        # 将 normalized_metrics 转换回 dict[str, float]（None 值会被过滤掉）
        # 但为了输出时能显示 "-"，我们需要保留 None
        # 所以返回类型改为 dict[str, float | None]
        per_thread_metrics_final: list[dict[str, float | None]] = normalized_metrics

        return (per_thread_metrics_final, avg_metrics)

    def _output_eval_metrics(self) -> None:
        """
        输出 eval 环境的 metric 结果

        1. 保存到 JSON 文件（logs/run_group/mode/metrics.json）
        2. 使用 rich table 在终端打印摘要（包含 per_thread 表格和平均值表格）
        """
        # 收集 metrics（每个 thread 的详细数据和平均值）
        result = self._collect_eval_metrics_per_thread_all_episodes()
        if result is None:
            # 回退到平均值输出
            avg_metrics = self._collect_eval_metrics()
            if not avg_metrics:
                return
            per_thread_metrics = []
            avg_metrics_only = avg_metrics
        else:
            per_thread_metrics, avg_metrics_only = result

        # ═══════════════════════════════════════════════════════════════
        # 1. 保存到 JSON 文件
        # ═══════════════════════════════════════════════════════════════
        if self._new_arch_logs_dir is not None:
            # _new_arch_logs_dir 已经是 logs_dir / run_group / mode
            # 添加 results/ 子目录
            metrics_dir = self._new_arch_logs_dir / "results"
            metrics_dir.mkdir(parents=True, exist_ok=True)
            metrics_file = metrics_dir / "metrics.json"

            # 保存 JSON（扩展格式：包含 per_thread 和 average）
            import json

            json_data: dict[str, Any] = {
                "per_thread": [
                    {
                        "thread_id": i,
                        "metrics": {k: v for k, v in metrics.items() if v is not None},
                    }
                    for i, metrics in enumerate(per_thread_metrics)
                ]
                if per_thread_metrics
                else [],
                "average": avg_metrics_only,
            }
            with open(metrics_file, "w", encoding="utf-8") as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            # NOTE: 使用 print 而非 logger，因为 rich 的 logger 会换行，影响复制路径
            print(f"✓ Metrics 已保存到: {metrics_file}")

        # ═══════════════════════════════════════════════════════════════
        # 2. 使用 rich table 打印摘要（包含 per_thread 表格和平均值表格）
        # ═══════════════════════════════════════════════════════════════
        try:
            from rich.table import Table
            from rich.console import Console

            # 解析 metrics 键名，提取 metric 名称和统计类型
            # 例如：package_angle_avg -> (package_angle, avg)
            stat_suffixes = [
                "_cnt",
                "_avg",
                "_sum",
                "_var",
                "_std",
                "_freq_distribute",
                "_freq_larger_than",
            ]

            # 解析平均值的 metrics，构建 metric_groups 结构
            metric_groups: dict[str, dict[str, float]] = {}
            for key, value in avg_metrics_only.items():
                metric_name = key
                stat_type = "value"

                # 查找最长的匹配后缀（处理嵌套情况，如 freq_larger_than）
                for suffix in sorted(stat_suffixes, key=len, reverse=True):
                    if key.endswith(suffix):
                        metric_name = key[: -len(suffix)]
                        stat_type = suffix[1:]  # 去掉前导下划线
                        break

                if metric_name not in metric_groups:
                    metric_groups[metric_name] = {}
                metric_groups[metric_name][stat_type] = value

            # ═══════════════════════════════════════════════════════════════
            # 表格 1：每个 thread 的详细数据
            # ═══════════════════════════════════════════════════════════════
            n_threads = len(per_thread_metrics)
            if n_threads > 0:
                # 创建每个 thread 的表格
                per_thread_table = Table(
                    title="Eval Metrics - Per Thread",
                    show_header=True,
                    header_style="bold cyan",
                )
                per_thread_table.add_column("Metric", style="cyan", no_wrap=False)
                per_thread_table.add_column("Type", style="green")

                # 添加每个 thread 的列（简化表头：只显示数字）
                for thread_id in range(n_threads):
                    per_thread_table.add_column(
                        str(thread_id),
                        justify="right",
                        style="yellow",
                    )

                # 按 metric 名称排序，然后按统计类型排序
                sorted_metrics = sorted(metric_groups.items())
                for metric_name, stats in sorted_metrics:
                    # 统计类型的显示顺序
                    stat_order = [
                        "cnt",
                        "avg",
                        "std",
                        "var",
                        "sum",
                        "freq_distribute",
                        "freq_larger_than",
                    ]
                    sorted_stats = sorted(
                        stats.items(),
                        key=lambda x: (
                            stat_order.index(x[0]) if x[0] in stat_order else 999,
                            x[0],
                        ),
                    )

                    # 添加行：首行显示 metric 名称，后续行留空
                    first_row = True
                    for stat_type, _ in sorted_stats:
                        # 构建完整的 metric 键名（用于查找每个 thread 的值）
                        metric_key = (
                            f"{metric_name}_{stat_type}"
                            if stat_type != "value"
                            else metric_name
                        )

                        # 收集每个 thread 的值
                        thread_values: list[str] = []
                        for thread_metrics in per_thread_metrics:
                            thread_value = thread_metrics.get(metric_key)
                            if thread_value is not None:
                                if isinstance(thread_value, float):
                                    thread_values.append(f"{thread_value:.2f}")
                                else:
                                    thread_values.append(str(thread_value))
                            else:
                                thread_values.append(
                                    "-"
                                )  # 缺失值显示为 "-"（None 或 key 不存在）

                        # 首行显示 metric 名称，后续行留空
                        metric_display = metric_name if first_row else ""

                        # 构建行数据：Metric | Type | 0 | 1 | ...
                        row_data = [metric_display, stat_type] + thread_values

                        per_thread_table.add_row(
                            *row_data,
                            end_section=(
                                stat_type == sorted_stats[-1][0]
                            ),  # 每组最后一行加分隔线
                        )
                        first_row = False

                console = Console()
                console.print(per_thread_table)
                print()  # 空行分隔

            # ═══════════════════════════════════════════════════════════════
            # 表格 2：平均值汇总
            # ═══════════════════════════════════════════════════════════════
            avg_table = Table(
                title="Eval Metrics - Average",
                show_header=True,
                header_style="bold cyan",
            )
            avg_table.add_column("Metric", style="cyan", no_wrap=False)
            avg_table.add_column("Type", style="green")
            avg_table.add_column("Value", justify="right", style="bold yellow")

            # 按 metric 名称排序，然后按统计类型排序
            sorted_metrics = sorted(metric_groups.items())
            for metric_name, stats in sorted_metrics:
                # 统计类型的显示顺序
                stat_order = [
                    "cnt",
                    "avg",
                    "std",
                    "var",
                    "sum",
                    "freq_distribute",
                    "freq_larger_than",
                ]
                sorted_stats = sorted(
                    stats.items(),
                    key=lambda x: (
                        stat_order.index(x[0]) if x[0] in stat_order else 999,
                        x[0],
                    ),
                )

                # 添加行：首行显示 metric 名称，后续行留空
                first_row = True
                for stat_type, value in sorted_stats:
                    # 格式化值
                    if isinstance(value, float):
                        value_str = f"{value:.4f}"
                    else:
                        value_str = str(value)

                    # 首行显示 metric 名称，后续行留空
                    metric_display = metric_name if first_row else ""

                    avg_table.add_row(
                        metric_display,
                        stat_type,
                        value_str,
                        end_section=(
                            stat_type == sorted_stats[-1][0]
                        ),  # 每组最后一行加分隔线
                    )
                    first_row = False

            console = Console()
            console.print(avg_table)

        except ImportError:
            # 如果没有 rich，使用普通打印
            print("\n=== Eval Metrics ===")
            if per_thread_metrics:
                print("\nPer Thread Metrics:")
                for thread_id, thread_metrics in enumerate(per_thread_metrics):
                    print(f"\nThread {thread_id}:")
                    for key, value in sorted(thread_metrics.items()):
                        if value is None:
                            print(f"  {key}: -")
                        elif isinstance(value, float):
                            print(f"  {key}: {value:.2f}")
                        else:
                            print(f"  {key}: {value}")
            print("\nAverage Metrics:")
            for key, value in sorted(avg_metrics_only.items()):
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")

    def _plot_time_series_and_analyze(self) -> None:
        """
        绘制时序图并分析稳态恢复时间

        从 eval_envs 中收集 TimeSeries Metric 的数据，绘制时序图并计算恢复时间。
        """
        if self._runner is None:
            return

        # 检查是否有 eval_envs
        if not hasattr(self._runner, "eval_envs") or self._runner.eval_envs is None:
            return

        from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase
        from mmarl.framework.core.env.plugins.core.metrics.time_series_metric import TimeSeriesMetric
        from mmarl.framework.core.runtime.plugins.optional.visualization import (
            TimeSeriesPlotter,
            PlotConfig,
            SteadyStateAnalyzer,
            SteadyStateConfig,
        )
        import json
        import numpy as np

        # 获取输出目录
        if self._new_arch_logs_dir is None:
            return

        results_dir = self._new_arch_logs_dir / "results"
        plots_dir = results_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        # 收集 TimeSeries Metric 数据
        eval_envs = self._runner.eval_envs
        rank_ts_data: dict[
            str, dict[int, dict[int, float]]
        ] = {}  # metric_name -> rank -> step -> value
        rank_ts_std: dict[
            str, dict[int, dict[int, float]]
        ] = {}  # metric_name -> rank -> step -> std
        rank_phase_data: dict[
            int, dict[int, int]
        ] = {}  # rank -> step -> phase_code（用于着色）

        # 从环境中收集 TimeSeries Metric
        if hasattr(eval_envs, "get_time_series_metrics"):
            # ShareSubprocVecEnv 的情况：使用 IPC 获取时序数据
            ts_metrics_list = eval_envs.get_time_series_metrics()
            for rank, ts_metrics_dict in enumerate(ts_metrics_list):
                if not ts_metrics_dict:
                    continue
                for metric_name, ts_data in ts_metrics_dict.items():
                    if metric_name not in rank_ts_data:
                        rank_ts_data[metric_name] = {}
                        rank_ts_std[metric_name] = {}

                    if ts_data:
                        rank_ts_data[metric_name][rank] = ts_data
                        # 如果是 phase_ts，单独保存用于着色
                        if metric_name == "phase_ts":
                            rank_phase_data[rank] = {
                                step: int(value) for step, value in ts_data.items()
                            }
        elif hasattr(eval_envs, "get_metrics"):
            # ShareSubprocVecEnv 的旧版本（没有 get_time_series_metrics 方法）
            # 这种情况无法获取时序数据，跳过
            pass
        elif hasattr(eval_envs, "envs"):
            # ShareDummyVecEnv 的情况
            for rank, env in enumerate(eval_envs.envs):
                if isinstance(env, MMARLEnvInterfaceWithPluginsBase):
                    for metric in env._metrics:
                        if isinstance(metric, TimeSeriesMetric):
                            metric_name = metric.name
                            ts_data = metric.get_time_series_data()
                            ts_std_data = metric.get_time_series_with_std()

                            if metric_name not in rank_ts_data:
                                rank_ts_data[metric_name] = {}
                                rank_ts_std[metric_name] = {}

                            if ts_data:
                                rank_ts_data[metric_name][rank] = ts_data
                                # 如果是 phase_ts，单独保存用于着色
                                if metric_name == "phase_ts":
                                    rank_phase_data[rank] = {
                                        step: int(value) for step, value in ts_data.items()
                                    }

                            if ts_std_data:
                                rank_std_dict: dict[int, float] = {}
                                for step, (mean_val, std_val) in ts_std_data.items():
                                    rank_std_dict[step] = std_val
                                rank_ts_std[metric_name][rank] = rank_std_dict
        if not rank_ts_data:
            logger.info("未找到 TimeSeries Metric 数据，跳过时序绘图")
            return

        # 获取扰动窗口配置（从 Playbook 或配置中）
        # 这里需要从环境配置中获取，暂时使用默认值
        disturbance_windows = [
            {"trigger_step": 200, "restore_step": 700},
        ]

        # 数据范围过滤：None 表示显示全部 step
        step_range = None

        # 计算每个 metric 的全局 ylim（统一所有 rank 的 Y 轴范围）
        metric_ylims: dict[str, tuple[float, float]] = {}
        for metric_name, rank_data in rank_ts_data.items():
            # 跳过 phase_ts（phase 编码使用固定范围）
            if metric_name == "phase_ts":
                continue

            # 收集所有 rank 的所有 step 的值
            all_values: list[float] = []
            for rank, ts_data in rank_data.items():
                # 应用 step_range 过滤（如果指定了范围）
                if step_range is not None:
                    min_step, max_step = step_range
                    filtered_data = {
                        step: value
                        for step, value in ts_data.items()
                        if min_step <= step <= max_step
                    }
                    all_values.extend(filtered_data.values())
                else:
                    # 显示全部 step
                    all_values.extend(ts_data.values())

            if all_values:
                # 计算全局 min/max，添加 5% 的边距
                ymin, ymax = min(all_values), max(all_values)
                margin = (
                    (ymax - ymin) * 0.05
                    if ymax > ymin
                    else abs(ymax) * 0.05
                    if ymax != 0
                    else 0.1
                )
                metric_ylims[metric_name] = (ymin - margin, ymax + margin)

        # 创建绘图器和分析器
        plotter = TimeSeriesPlotter(config=PlotConfig())
        analyzer = SteadyStateAnalyzer(config=SteadyStateConfig())

        # 为每个 TimeSeries Metric 绘制图表
        for metric_name, rank_data in rank_ts_data.items():
            # 确定 y 轴标签
            ylabel_map = {
                "package_angle_ts": "Package Angle (deg)",
                "package_angular_velocity_ts": "Angular Velocity (deg/s)",
                "package_angle_derivative_ts": "Angular Acceleration (deg/s per step)",
                "package_y_ts": "Y Position (m)",
                "package_y_velocity_ts": "Y Velocity (m/s)",
                "phase_ts": "Phase Code",
            }
            ylabel = ylabel_map.get(metric_name, metric_name.replace("_", " ").title())

            # 跳过 phase_ts 的单独绘图（只用于着色其他图）
            if metric_name == "phase_ts":
                continue

            # 分析恢复时间（主要使用角速度）
            recovery_results: dict[int, list] = {}
            recovery_points: dict[int, list[int]] = {}

            if metric_name == "package_angular_velocity_ts":
                # 使用角速度分析稳态
                all_results = analyzer.analyze_multiple_ranks(
                    rank_data, disturbance_windows
                )
                for rank, results in all_results.items():
                    recovery_results[rank] = results
                    recovery_points[rank] = [
                        r.recovery_step for r in results if r.recovery_step is not None
                    ]

            # 获取该 metric 的全局 ylim（如果已计算）
            ylim = metric_ylims.get(metric_name)

            # 绘制多 rank 子图（传入 phase 数据用于着色）
            plotter.plot_multiple_ranks(
                rank_data=rank_data,
                title=f"{ylabel} - All Ranks",
                ylabel=ylabel,
                output_path=plots_dir / f"time_series_{metric_name}_all_ranks.png",
                disturbance_windows=disturbance_windows,
                recovery_points=recovery_points if recovery_points else None,
                show_std=rank_ts_std.get(metric_name),
                step_range=step_range,
                phase_data=rank_phase_data if rank_phase_data else None,
                ylim=ylim,
            )

            # 为每个 rank 单独绘制（传入 phase 数据用于着色）
            rank_dir = plots_dir / f"{metric_name}_by_rank"
            plotter.plot_by_rank_separate(
                rank_data=rank_data,
                title_template=f"{ylabel} - Rank {{rank}}",
                ylabel=ylabel,
                output_dir=rank_dir,
                disturbance_windows=disturbance_windows,
                recovery_points=recovery_points if recovery_points else None,
                show_std=rank_ts_std.get(metric_name),
                step_range=step_range,
                phase_data=rank_phase_data if rank_phase_data else None,
                ylim=ylim,
            )

        # 保存稳态分析结果（如果有）
        if recovery_results:
            # 生成摘要
            rank_groups = None  # 可以从配置中获取
            summary = analyzer.generate_summary(recovery_results, rank_groups)

            # 保存 JSON
            analysis_file = results_dir / "steady_state_analysis.json"
            with open(analysis_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "disturbance_windows": disturbance_windows,
                        "per_rank": [
                            {
                                "rank": rank,
                                "recovery_times": [
                                    r.recovery_time
                                    for r in results
                                    if r.recovery_time is not None
                                ],
                                "avg_recovery_time": float(
                                    np.mean(
                                        [
                                            r.recovery_time
                                            for r in results
                                            if r.recovery_time is not None
                                        ]
                                    )
                                )
                                if any(r.recovery_time is not None for r in results)
                                else None,
                            }
                            for rank, results in recovery_results.items()
                        ],
                        "summary": summary.get("summary", {}),
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            print(f"✓ 稳态分析结果已保存到: {analysis_file}")

        print(f"✓ 时序图已保存到: {plots_dir}")

    def _log_model_to_wandb(self) -> None:
        """训练结束后上传模型到 wandb"""
        if not self._wandb_initialized:
            return
        if self._runner is None or not hasattr(self._runner, "save_dir"):
            return

        import wandb

        save_dir = self._runner.save_dir
        # 生成模型名称：{run_name}
        model_name = self._generate_run_name(self._mnemonic)

        try:
            wandb.log_model(path=save_dir, name=model_name)
            logger.info("✓ 模型已上传到 wandb: %s", model_name)
        except Exception as e:
            logger.warning("上传模型到 wandb 失败: %s", e)

    def _finish_wandb(self) -> None:
        """关闭 Wandb（训练模式时先上传模型）"""
        if self._wandb_initialized:
            # 训练模式：上传模型
            # 检查是否是训练模式（通过检查是否有 mnemonic 和 runner 是否有 save_dir）
            if (
                self._mnemonic is not None
                and self._runner is not None
                and hasattr(self._runner, "save_dir")
            ):
                self._log_model_to_wandb()

            import wandb

            wandb.finish()
            self._wandb_initialized = False

    def _render(self) -> None:
        """
        执行渲染逻辑

        功能：
        1. 调用 runner.render() 获取渲染结果
        2. 导出 GIF 和视频
        3. 对于 MultiWalker 环境，保存观测数据到 JSON
        """
        from mmarl.framework.core.configs.env_id import EnvId

        # 确保 runner 已初始化
        if self._runner is None:
            raise RuntimeError("Runner 未初始化，请先调用 _build_runner")

        render_mode = "rgb_array"
        result = self._runner.render(render_mode)
        if result is None:
            return

        rgb_array: Any
        rewards_arr: Any
        extra_data: dict[str, Any]

        if isinstance(result, tuple):
            if len(result) == 3:
                rgb_array, rewards_arr, extra_data = result
            elif len(result) == 4:
                rgb_array, rewards_arr, episode_obses_arr, lidar_obs_arr = result
                extra_data = {
                    "episode_obses_arr": episode_obses_arr,
                    "lidar_obs_arr": lidar_obs_arr,
                }
            elif len(result) == 2:
                rgb_array, rewards_arr = result
                extra_data = {}
            else:
                raise ValueError(f"不支持的 render 返回结构: tuple[{len(result)}]")
        else:
            raise TypeError(f"render 返回值类型错误: {type(result)}")

        # 生成配置名称
        algo_name = self.experiment.algo_id.value
        env_name = self.experiment.env_id.harl_name
        exp_name = self.get_default_exp_name()
        config_name = f"[{algo_name}]<{env_name}>_{exp_name}"

        # 导出 GIF 和视频
        if rgb_array is not None:
            output_dir = self._setup_results_dir()
            self._export_gif(
                config_name=config_name,
                frames_arr=rgb_array,
                rewards_arr=rewards_arr,
                output_dir=output_dir,
            )

        # 对于 MultiWalker 环境，保存观测数据
        is_multiwalker = self.experiment.env_id in (
            EnvId.PETTINGZOO_MW,
            EnvId.PETTINGZOO_MW_LLM,
        )
        episode_obses_arr = extra_data.get("episode_obses_arr")
        lidar_obs_arr = extra_data.get("lidar_obs_arr")

        if is_multiwalker and episode_obses_arr is not None:
            output_dir = self._setup_results_dir()
            data_dir = output_dir / "data"
            data_dir.mkdir(parents=True, exist_ok=True)

            # 保存 episode observations
            episode_json_path = data_dir / f"{config_name}_episode_obses.json"

            # 将 numpy 数组转换为列表以便 JSON 序列化
            episode_obses_serializable = []
            for episode in episode_obses_arr:
                episode_serializable = []
                for agent_obses in episode:
                    episode_serializable.append(
                        [
                            obs.tolist() if hasattr(obs, "tolist") else obs
                            for obs in agent_obses
                        ]
                    )
                episode_obses_serializable.append(episode_serializable)

            with open(episode_json_path, "w", encoding="utf-8") as f:
                json.dump(episode_obses_serializable, f, ensure_ascii=False)

            print(f"Episode observations 已保存到: {episode_json_path}")

            # 保存 lidar observations
            if lidar_obs_arr is not None:
                lidar_json_path = data_dir / f"{config_name}_lidar_obs.json"
                with open(lidar_json_path, "w", encoding="utf-8") as f:
                    json.dump(lidar_obs_arr, f, ensure_ascii=False)

                print(f"Lidar observations 已保存到: {lidar_json_path}")

    def _export_gif(
        self,
        config_name: str,
        frames_arr: list,
        rewards_arr: list,
        output_dir: Path,
    ) -> None:
        """
        导出 GIF 和视频文件

        :param config_name: 配置名称，用于生成文件名
        :param frames_arr: 帧数组列表（每个 episode 一个数组）
        :param rewards_arr: 奖励数组列表（每个 episode 一个值）
        :param output_dir: 输出目录
        """
        try:
            import imageio
            from moviepy.video.io.VideoFileClip import VideoFileClip
        except ImportError:
            print("Warning: imageio or moviepy not installed, skipping video export")
            return

        print(f"正在为 {config_name} 导出 GIF/视频...")
        print(f"  共 {len(frames_arr)} 个 episodes 需要处理（并行处理）")

        # 创建视频文件夹
        video_dir = output_dir / "videos" / config_name
        video_dir.mkdir(parents=True, exist_ok=True)

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 内部函数：处理单个 episode
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        def process_episode(
            episode_idx: int, frames: list, rewards: float
        ) -> tuple[int, bool, str]:
            """
            处理单个 episode 的 GIF 生成和 MP4 转换

            :return: (episode_idx, success, message)
            """
            # 过滤掉 None 值
            valid_frames = [f for f in frames if f is not None]
            if not valid_frames:
                return (episode_idx, False, "没有有效的帧数据")

            gif_path = video_dir / f"{config_name}_{episode_idx}_[{rewards:.2f}].gif"
            mp4_path = video_dir / f"{config_name}_{episode_idx}_[{rewards:.2f}].mp4"

            try:
                # 生成 GIF
                imageio.mimwrite(str(gif_path), valid_frames, duration=10)

                # 转换为 MP4
                clip = VideoFileClip(str(gif_path))
                clip.write_videofile(str(mp4_path), codec="libx264", logger=None)
                clip.close()

                # 删除临时 GIF 文件
                gif_path.unlink()

                return (episode_idx, True, f"{len(valid_frames)} 帧")
            except Exception as e:
                return (episode_idx, False, str(e))

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 并行处理所有 episodes
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # 过滤掉 None 的 episodes
        valid_episodes = [
            (i, frames, rewards_arr[i])
            for i, frames in enumerate(frames_arr)
            if frames is not None
        ]

        if not valid_episodes:
            print("  没有有效的 episode 数据")
            return

        # 使用线程池并行处理（最多 8 个线程）
        max_workers = min(8, len(valid_episodes))
        success_count = 0
        fail_count = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_episode, idx, frames, rewards): idx
                for idx, frames, rewards in valid_episodes
            }

            for future in as_completed(futures):
                episode_idx = futures[future]
                try:
                    idx, success, message = future.result()
                    if success:
                        print(f"  [Episode {idx + 1}/{len(frames_arr)}] ✓ ({message})")
                        success_count += 1
                    else:
                        print(
                            f"  [Episode {idx + 1}/{len(frames_arr)}] ✗ 跳过: {message}"
                        )
                        fail_count += 1
                except Exception as e:
                    print(
                        f"  [Episode {episode_idx + 1}/{len(frames_arr)}] ✗ 异常: {e}"
                    )
                    fail_count += 1

        print(f"视频已导出到: {video_dir} (成功: {success_count}, 失败: {fail_count})")

    def _cleanup(self) -> None:
        """清理资源（atexit 注册）"""
        if self._runner is not None:
            self._runner.close()
        self._finish_wandb()

    def _run_mode(self, mode: Literal["train", "eval", "eval_every", "render"]) -> None:
        """
        根据模式运行 runner

        :param mode: 运行模式
        """
        if self._runner is None:
            raise RuntimeError("Runner 未初始化，请先调用 _build_runner")

        if mode == "train":
            self._runner.run()
        elif mode == "eval":
            self._runner.eval()
            # 在 eval 结束后收集 metric 结果并 log 到 wandb
            self._log_eval_metrics()
        elif mode == "eval_every":
            if hasattr(self._runner, "eval_every_thread_sync"):
                # OnPolicyBaseRunner 的 eval_every_thread_sync() 不需要参数
                self._runner.eval_every_thread_sync()
            else:
                # OffPolicyBaseRunner 的 eval_every_thread_sync() 需要 step 参数
                # 这里使用 0 作为占位符，因为 eval_every 模式下 step 不重要
                self._runner.eval_every_thread_sync(step=0)
            # 在 eval 结束后收集 metric 结果并 log 到 wandb
            self._log_eval_metrics()
        elif mode == "render":
            self._render()
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def get_default_exp_name(self) -> str:
        """
        获取默认实验名称

        优先级：
        1. 从实验目录名推断（如果 Entrypoint 在实验目录中）
        2. 从类名推断（去掉 "Entrypoint" 后缀并转为 snake_case）
        3. 返回 "default"

        子类可以覆写此方法以提供自定义逻辑。

        :return: 默认实验名称
        """
        try:
            # 尝试从文件路径推断实验名称
            cls = self.__class__
            cls_file = inspect.getfile(cls)
            entrypoint_file = Path(cls_file).resolve()

            # 如果在 experiments/ 目录下，使用父目录名
            if "experiments" in entrypoint_file.parts:
                # 找到 experiments/ 的索引
                exp_idx = entrypoint_file.parts.index("experiments")
                if exp_idx + 1 < len(entrypoint_file.parts):
                    # 返回 experiments/ 后的第一个目录名
                    return entrypoint_file.parts[exp_idx + 1]
        except (TypeError, OSError, ValueError):
            pass

        # 回退方案：从类名推断（去掉 "Entrypoint" 后缀并转为 snake_case）
        cls_name = self.__class__.__name__
        if cls_name.endswith("Entrypoint"):
            cls_name = cls_name[:-10]  # 去掉 "Entrypoint"

        # 转换为 snake_case（简单实现）
        import re

        exp_name = re.sub(r"(?<!^)(?=[A-Z])", "_", cls_name).lower()
        return exp_name if exp_name else "default"

    def run(
        self,
        mode: Literal["train", "eval", "eval_every", "render"] = "train",
        exp_name: str | None = None,
        mnemonic: str | None = None,
    ) -> None:
        """
        统一入口：完成配置转换、runner 构建与执行

        :param mode: 运行模式
        :param exp_name: 实验名称（None 时自动推断）
        :param mnemonic: 助记词（train 模式强制要求）
        """
        # 自动推断 exp_name
        if exp_name is None:
            exp_name = self.get_default_exp_name()

        # 验证 train 模式下的助记词
        if mode == "train" and mnemonic is None:
            mnemonic = input("请输入助记词（mnemonic）以标识本次训练: ").strip()
            if not mnemonic:
                raise ValueError("训练模式必须提供助记词")

        # 保存 mnemonic
        self._mnemonic = mnemonic

        # 1. 设置 results 目录
        results_dir = self._setup_results_dir()

        # ✨ 2. 预先初始化 wandb（在创建 Runner 之前）
        # 这样 wandb.tensorboard.patch 会在 SummaryWriter 创建之前被调用
        if self.experiment.wandb is not None and self.experiment.wandb.enabled:
            self._init_wandb_before_runner(mode, exp_name, results_dir, mnemonic)

        # 3. 构造 runner（runner 会自己构建环境）
        self._build_runner(mode, exp_name)

        # 4. 完成 wandb 初始化（如果尚未初始化）
        if not self._wandb_initialized:
            self._init_wandb(exp_name, job_type=mode, mnemonic=mnemonic)

        # 5. 运行
        self._run_mode(mode)

        # 6. 关闭 wandb
        self._finish_wandb()

        # 7. 日志/metrics 在 runner.logger 中自动写入 results 目录

    @classmethod
    def cli_entrypoint(cls, **kwargs: Any) -> None:
        """
        标准 CLI 入口点：解析命令行参数并运行实验

        这是一个类方法，允许在不实例化的情况下直接调用。
        适用于 99% 的实验场景，无需每个实验重复编写 argparse 逻辑。

        用法：
        ```python
        if __name__ == "__main__":
            Entrypoint.cli_entrypoint()
        ```

        高级用法（覆写参数）：
        ```python
        if __name__ == "__main__":
            Entrypoint.cli_entrypoint(
                experiment_override=custom_experiment,
                extra_args_parser=my_custom_parser,
            )
        ```

        :param kwargs: 可选参数
            - experiment_override: 覆盖实验配置（如果不想使用构造函数中的 experiment）
            - extra_args_parser: 自定义 ArgumentParser（用于添加额外参数）
        """
        # 创建命令行参数解析器
        parser = kwargs.get("extra_args_parser", argparse.ArgumentParser())
        if parser.description is None:
            parser.description = "运行 MMARL 实验"

        # 添加标准参数
        parser.add_argument(
            "--mode",
            type=str,
            default="train",
            choices=["train", "eval", "render"],
            help="运行模式：train/eval/render",
        )
        parser.add_argument(
            "--exp-name",
            type=str,
            default=None,
            help="实验名称（默认自动推断）",
        )
        parser.add_argument(
            "--mnemonic",
            type=str,
            default=None,
            help="助记词（train 模式强制要求，用于标识本次训练）",
        )

        # 解析参数
        args = parser.parse_args()

        # 实例化 Entrypoint
        experiment_override = kwargs.get("experiment_override", None)
        if experiment_override is not None:
            # 使用覆盖的实验配置
            instance = cls(experiment_override)
        else:
            # 使用默认构造函数（假设子类已经在 __init__ 中设置了 experiment）
            instance = cls()  # type: ignore[call-arg]

        # 运行实验
        instance.run(mode=args.mode, exp_name=args.exp_name, mnemonic=args.mnemonic)
