"""
CustomizedEnv 基类：统一管理定制环境的组件

设计原则：
- 一个 customized_env = 一个类
- 所有组件（Entrypoints、Config、Overrides）从该类获取
- 提供 run() 方法，一行调用即可运行
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Type, TYPE_CHECKING, cast

from mmarl.framework.core.configs.hydra_config import RunMode
from common_logger import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
    from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
    from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint
    from mmarl.framework.core.runtime.entrypoints.sweep import BaseSweepEntrypoint
    from mmarl.framework.core.runtime.entrypoints.debug import BaseDebugEntrypoint
    from mmarl.framework.core.runtime.entrypoints.debug_session import BaseDebugSessionEntrypoint
    from mmarl.framework.core.runtime.plugins.optional.debug import BaseDebugHandler
    from mmarl.framework.core.configs.hydra_config import HydraRunConfig, StrictHydraRunConfig
else:
    BaseTrainEntrypoint = Any
    BaseEvalEntrypoint = Any
    BaseRenderEntrypoint = Any
    BaseSweepEntrypoint = Any
    BaseDebugEntrypoint = Any
    BaseDebugSessionEntrypoint = Any
    BaseDebugHandler = Any
    HydraRunConfig = Any
    StrictHydraRunConfig = Any


@dataclass
class EntrypointBundle:
    """
    Entrypoint 容器

    统一管理多种模式的 Entrypoint 类（sweep、eval_once、eval_every、debug、debug_session 为可选）
    """

    train: Type["BaseTrainEntrypoint"]
    eval: Type["BaseEvalEntrypoint"]
    render: Type["BaseRenderEntrypoint"]
    sweep: Type["BaseSweepEntrypoint"] | None = None  # 可选，超参数搜索
    eval_once: Type["BaseEvalEntrypoint"] | None = None  # 可选，eval_once 模式
    eval_every: Type["BaseEvalEntrypoint"] | None = None  # 可选，eval_every 模式
    debug: Type["BaseDebugEntrypoint"] | None = None  # 可选，debug 模式
    debug_session: Type["BaseDebugSessionEntrypoint"] | None = None  # 可选，debug_session 模式


class BaseCustomizedEnv(ABC):
    """
    CustomizedEnv 母类

    核心职责：
    1. 提供所有组件的统一获取入口
    2. 提供 run() 方法，一行调用即可运行

    使用方式：
    ```python
    from .exp_config import MyConfig

    class MyCustomizedEnv(BaseCustomizedEnv):
        # ═══════════════════════════════════════════════════════════════════
        #  类属性：直接指定配置类（简洁）
        # ═══════════════════════════════════════════════════════════════════
        default_config_cls = MyConfig

        # ═══════════════════════════════════════════════════════════════════
        #  方法：延迟导入避免循环依赖
        # ═══════════════════════════════════════════════════════════════════
        @classmethod
        def get_entrypoints(cls) -> EntrypointBundle:
            from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint
            return EntrypointBundle(
                train=TrainEntrypoint,
                eval=EvalEntrypoint,
                render=RenderEntrypoint,
            )
    ```
    """

    # ═══════════════════════════════════════════════════════════════════════════
    #  类属性：子类必须指定
    # ═══════════════════════════════════════════════════════════════════════════
    default_config_cls: Type["HydraRunConfig"]
    snapshot_modules: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def get_snapshot_files(cls, cfg: "HydraRunConfig") -> tuple[Path, ...]:
        """可选的场景输入文件；由实验声明，框架不识别环境特定字段。"""
        return ()

    # ═══════════════════════════════════════════════════════════════════════════
    #  抽象方法：需要延迟导入的用方法
    # ═══════════════════════════════════════════════════════════════════════════
    @classmethod
    @abstractmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        """
        获取 Entrypoint 容器（使用方法以支持延迟导入）

        :return: 包含 train/eval/render 三个 Entrypoint 类的容器
        """
        pass

    @classmethod
    def get_default_config_cls(cls) -> Type["HydraRunConfig"]:
        """
        获取默认配置类

        :return: 默认的配置类（继承自 HydraRunConfig 的 dataclass）
        """
        return cls.default_config_cls

    @classmethod
    def get_entrypoint(cls, mode: RunMode) -> Type:
        """
        根据 mode 获取对应 Entrypoint

        :param mode: 运行模式
        :return: 对应的 Entrypoint 类
        """
        bundle = cls.get_entrypoints()
        # mode 是 RunMode 枚举，需要 .value 获取属性名（"train"/"eval"/"render"）
        return getattr(bundle, mode.value)

    @classmethod
    def run(
        cls, cfg: "HydraRunConfig", debug_handler: "BaseDebugHandler | None" = None
    ) -> None:
        """
        统一运行入口

        封装所有逻辑：获取 Entrypoint、转换 Config、执行、创建快照
        config.py 只需调用此方法即可

        :param cfg: Hydra 配置对象（继承自 HydraRunConfig）
        """
        from mmarl.framework.core.runtime.plugins.core.snapshot.snapshot import SnapshotManager
        from common_logger import setup_logger
        from omegaconf import OmegaConf

        # ═══════════════════════════════════════════════════════════════
        # 边界转换：OmegaConf DictConfig → Python dataclass（递归转换整个配置树）
        # ═══════════════════════════════════════════════════════════════
        cfg = cast("StrictHydraRunConfig", OmegaConf.to_object(cfg) if OmegaConf.is_config(cfg) else cfg)

        # ═══════════════════════════════════════════════════════════════
        # 初始化 Logger（在所有逻辑之前）
        # ═══════════════════════════════════════════════════════════════
        log_level = getattr(cfg, "log_level", "INFO")
        setup_logger(log_level)

        # ═══════════════════════════════════════════════════════════════
        # 转换 mode：RunMode 枚举 → 字符串（"train"/"eval"/"render"/"sweep"）
        # 原因：路径拼接时需要字符串，否则会被字符串化为 "RunMode.TRAIN"
        # ═══════════════════════════════════════════════════════════════
        mode = cfg.mode.value if hasattr(cfg.mode, "value") else str(cfg.mode)

        # 推断 config.py 路径（调用栈中查找）
        config_file_path = cls._infer_config_file_path()

        # ═══════════════════════════════════════════════════════════════
        # Sweep 模式：独立处理流程
        # 不需要快照（sweep 启动的各个 train 任务会自己创建快照）
        # ═══════════════════════════════════════════════════════════════
        if mode == "sweep":
            cls._run_sweep(cfg, config_file_path)
            return

        # 推断目录路径
        results_dir, logs_dir = cls._infer_directories()

        # ✨ 生成 run_group（在创建 SnapshotManager 之前）
        # 优先使用 manual_path（如果设置了）
        run_group_cfg = getattr(cfg, "run_group", None)

        # 提取 manual_path（支持 dict 和对象两种形式）
        manual_path = None
        if run_group_cfg is not None:
            if isinstance(run_group_cfg, dict):
                manual_path = run_group_cfg.get("manual_path")
            elif hasattr(run_group_cfg, "manual_path"):
                manual_path = run_group_cfg.manual_path

        if manual_path is not None:
            run_group = manual_path
        else:
            from mmarl.framework.core.runtime.plugins.core.path_manager.path_manager import PathManager

            env_id = getattr(cfg.env_cfg, "env_id")
            env_name = env_id.value
            run_group = PathManager.generate_run_group(env_name)

        # 创建快照管理器（传入 run_group）
        snapshot_manager = SnapshotManager(
            customized_env=cls,
            config_file_path=config_file_path,
            results_dir=results_dir,
            logs_dir=logs_dir,
            mode=mode,
            run_group=run_group,  # ✨ 传入 run_group
            source_files=cls.get_snapshot_files(cfg),
        )

        # 创建快照（在运行前）
        snapshot_manager.create_snapshots()

        # 获取 Entrypoint 并运行
        assert mode in (
            "train",
            "eval",
            "render",
            "eval_once",
            "eval_every",
            "debug",
            "debug_session",
        ), "[ERROR] Invalid mode: {}".format(mode)

        # 获取 entrypoints（用于判断是否使用自定义 eval_once/eval_every）
        entrypoints = cls.get_entrypoints()

        # 处理 eval_once、eval_every、debug 和 debug_session 模式
        if mode == "eval_once":
            # 优先使用 eval_once，否则使用 eval（传入 is_eval_once=True）
            if entrypoints.eval_once is not None:
                entrypoint_cls = entrypoints.eval_once
            else:
                entrypoint_cls = entrypoints.eval
        elif mode == "eval_every":
            # 优先使用 eval_every，否则使用 eval（传入 is_eval_every=True）
            if entrypoints.eval_every is not None:
                entrypoint_cls = entrypoints.eval_every
            else:
                entrypoint_cls = entrypoints.eval
        elif mode == "debug":
            # Debug 模式：必须提供 debug_handler
            if debug_handler is None:
                raise ValueError("DEBUG 模式需要提供 debug_handler 参数")
            if entrypoints.debug is not None:
                entrypoint_cls = entrypoints.debug
            else:
                raise ValueError(
                    "DEBUG 模式需要注册 DebugEntrypoint，请在 get_entrypoints() 中返回 debug=DebugEntrypoint"
                )
        elif mode == "debug_session":
            # DebugSession 模式：必须提供 debug_session 配置

            debug_session_cfg = getattr(cfg, "debug_session", None)
            if debug_session_cfg is None:
                raise ValueError(
                    "DEBUG_SESSION 模式需要提供 debug_session 配置，"
                    "请在 RunConfig 中添加 debug_session: DebugSessionConfig 字段"
                )
            if entrypoints.debug_session is not None:
                entrypoint_cls = entrypoints.debug_session
            else:
                raise ValueError(
                    "DEBUG_SESSION 模式需要注册 DebugSessionEntrypoint，"
                    "请在 get_entrypoints() 中返回 debug_session=DebugSessionEntrypoint"
                )
        else:
            entrypoint_cls = cls.get_entrypoint(cfg.mode)

        logger.debug("entrypoint_cls: %s", cfg)

        # ═══════════════════════════════════════════════════════════════
        # 通过 cfg.to_experiment() 构造 ExperimentConfig
        # 这样子类覆写的 to_experiment() 会被正确调用
        # ═══════════════════════════════════════════════════════════════
        experiment = cfg.to_experiment()  # type: ignore

        # ═══════════════════════════════════════════════════════════════
        # 统一处理 checkpoint（三种模式都支持）
        # ═══════════════════════════════════════════════════════════════
        from mmarl.framework.core.configs.configs import CheckpointConfig

        # 从配置中获取 checkpoint（支持嵌套结构）
        checkpoint = getattr(cfg, "checkpoint", None)
        if checkpoint is None:
            checkpoint = CheckpointConfig(from_experiment=None, path=None)

        # eval/render/eval_once/eval_every/debug/debug_session 模式：必须传递 checkpoint
        if mode in ("eval", "render", "eval_once", "eval_every", "debug", "debug_session"):
            # eval_once 模式：如果使用默认 eval entrypoint，传入 is_eval_once=True
            if mode == "eval_once" and entrypoints.eval_once is None:
                # 检查 entrypoint_cls 的 __init__ 是否支持 is_eval_once 参数
                import inspect

                sig = inspect.signature(entrypoint_cls.__init__)
                if "is_eval_once" in sig.parameters:
                    entrypoint = entrypoint_cls(
                        experiment, checkpoint, is_eval_once=True
                    )
                else:
                    # 如果不支持，先创建实例，然后设置属性
                    entrypoint = entrypoint_cls(experiment, checkpoint)
                    entrypoint.is_eval_once = True
            # eval_every 模式：如果使用默认 eval entrypoint，传入 is_eval_every=True
            elif mode == "eval_every" and entrypoints.eval_every is None:
                # 检查 entrypoint_cls 的 __init__ 是否支持 is_eval_every 参数
                import inspect

                sig = inspect.signature(entrypoint_cls.__init__)
                if "is_eval_every" in sig.parameters:
                    entrypoint = entrypoint_cls(
                        experiment, checkpoint, is_eval_every=True
                    )
                else:
                    # 如果不支持，先创建实例，然后设置属性
                    entrypoint = entrypoint_cls(experiment, checkpoint)
                    entrypoint.is_eval_every = True
            elif mode == "debug":
                # Debug 模式：传递 handler
                entrypoint = entrypoint_cls(experiment, checkpoint, debug_handler)
            elif mode == "debug_session":
                # DebugSession 模式：传递 debug_session_cfg
                debug_session_cfg = getattr(cfg, "debug_session", None)
                if debug_session_cfg is None:
                    raise ValueError("DEBUG_SESSION 模式需要提供 debug_session 配置")
                entrypoint = entrypoint_cls(experiment, checkpoint, debug_session_cfg)
            else:
                entrypoint = entrypoint_cls(experiment, checkpoint)
        # train 模式：如果 checkpoint 有配置，也传递（用于续训）
        elif (
            checkpoint.path is not None
            or checkpoint.from_experiment is not None
            or checkpoint.run is not None
            or checkpoint.relative_path is not None
        ):
            entrypoint = entrypoint_cls(experiment, checkpoint)
        else:
            # train 模式：无 checkpoint，正常训练
            entrypoint = entrypoint_cls(experiment)

        # ═══════════════════════════════════════════════════════════════
        # 传递基础 results 目录（不包含 run_group）
        # 让 HARL 的 init_dir 来拼接 run_group 和 job_type
        # ═══════════════════════════════════════════════════════════════
        entrypoint._new_arch_results_dir = snapshot_manager.results_run_dir / "result"
        entrypoint._new_arch_logs_dir = snapshot_manager.logs_run_dir

        # ✨ 传递快照管理器的路径（用于正确的路径拼接）
        entrypoint._snapshot_results_dir = results_dir

        # ✨ 传递 run_group（确保整个流程使用同一个时间戳，避免生成两个不同的日志文件夹）
        entrypoint._run_group = run_group

        # 从 config.py 路径推断 mnemonic（用于 train 模式）
        mnemonic = cls._infer_mnemonic()

        # 运行 entrypoint
        if mode == "train":
            entrypoint.run(mnemonic=mnemonic)
        else:
            entrypoint.run()

    @classmethod
    def _run_sweep(cls, cfg: "HydraRunConfig", config_file_path: "Path") -> None:
        """
        运行 Sweep 模式

        独立处理流程：
        1. 获取 SweepEntrypoint
        2. 传递 sweep 配置和 config 路径
        3. 执行 sweep（初始化 + 启动 agents）

        :param cfg: Hydra 配置对象
        :param config_file_path: config.py 文件路径
        """
        from mmarl.framework.core.configs.configs import SweepConfig
        from mmarl.framework.core.runtime.entrypoints.sweep import BaseSweepEntrypoint

        # 获取 sweep entrypoint 类
        bundle = cls.get_entrypoints()
        sweep_entrypoint_cls = bundle.sweep

        # 如果未配置 sweep entrypoint，使用默认的 BaseSweepEntrypoint
        if sweep_entrypoint_cls is None:
            sweep_entrypoint_cls = BaseSweepEntrypoint

        # 获取 sweep 配置
        sweep_cfg = getattr(cfg, "sweep", None)
        if sweep_cfg is None:
            sweep_cfg = SweepConfig()

        # 创建并运行 sweep entrypoint
        entrypoint = sweep_entrypoint_cls(sweep_cfg, config_file_path)
        entrypoint.run()

    @classmethod
    def _infer_config_file_path(cls) -> "Path":
        """
        推断 config.py 文件路径

        通过调用栈查找调用 run() 的文件。

        :return: config.py 文件路径
        """
        import inspect

        # 查找调用栈中第一个不在 mmarl 框架内的文件
        for frame_info in inspect.stack():
            file_path = Path(frame_info.filename).resolve()
            if "mmarl/framework" not in str(file_path) and file_path.suffix == ".py":
                return file_path

        # 如果找不到，使用当前工作目录
        return Path.cwd() / "config.py"

    @classmethod
    def _infer_directories(cls) -> tuple["Path", "Path"]:
        """
        推断 results 和 logs 目录路径

        从 config.py 路径推断：
        - results: new_arch/results/
        - logs: config.py 同目录下的 logs/ 文件夹

        :return: (results_dir, logs_dir)
        """
        config_path = cls._infer_config_file_path()

        # 查找 new_arch 目录
        current = config_path.parent
        while current != current.parent:
            if current.name == "new_arch":
                break
            current = current.parent
        else:
            # 如果找不到，使用当前工作目录
            current = Path.cwd()

        # results 目录
        results_dir = current / "results"

        # logs 目录：config.py 同目录下的 logs/ 文件夹
        # 例如：runs/251230/sumo_baseline/logs/
        logs_dir = config_path.parent / "logs"

        return results_dir, logs_dir

    @classmethod
    def _infer_mnemonic(cls) -> str | None:
        """
        推断助记词

        从 config.py 路径推断：runs/YYMMDD/{助记词}/config.py

        :return: 助记词，如果无法推断则返回 None
        """
        config_path = cls._infer_config_file_path()

        if "runs" in config_path.parts:
            runs_idx = config_path.parts.index("runs")
            if runs_idx + 2 < len(config_path.parts):
                # runs/YYMMDD/{助记词}/
                return config_path.parts[runs_idx + 2]

        return None
