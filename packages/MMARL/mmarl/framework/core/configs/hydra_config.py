"""
Hydra 运行配置基类

设计原则：
- HydraRunConfig 提供默认的 to_experiment() 实现
- 子类通过实例属性定义 train_algo_cfg 和 eval_algo_cfg，符合 OmegaConf 要求
- env_id 和 algo_id 从 env_cfg 和 algo_cfg 中自动获取
"""

from abc import ABC
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol
from enum import Enum

if TYPE_CHECKING:
    from mmarl.framework.core.configs.configs import (
        ExperimentConfig,
        BaseAlgoConfig,
        BaseEnvConfig,
        WandbConfig,
        SweepConfig,
    )
    from mmarl.framework.core.env import EnvId
    from mmarl.framework.core.configs.algo_id import AlgoId
    from mmarl.framework.core.configs.algo_configs import MultiAlgoEvalConfig
else:
    ExperimentConfig = Any
    BaseAlgoConfig = Any
    BaseEnvConfig = Any
    WandbConfig = Any
    SweepConfig = Any
    EnvId = Any
    AlgoId = Any
    MultiAlgoEvalConfig = Any


class RunMode(str, Enum):
    TRAIN = "train"
    EVAL = "eval"
    RENDER = "render"
    EVAL_ONCE = "eval_once"
    EVAL_EVERY = "eval_every"
    SWEEP = "sweep"
    DEBUG = "debug"
    DEBUG_SESSION = "debug_session"


# ════════════════════════════════════════════════════════════════
# Protocol：定义 to_experiment() 期望的属性结构
# ════════════════════════════════════════════════════════════════


class RunConfigProtocol(Protocol):
    """
    运行配置协议

    定义 to_experiment() 方法期望 self 具有的属性。
    使用 Protocol 而非在基类中定义属性，允许子类使用更具体的类型
    （如 TransientEnvConfig 替代 BaseEnvConfig），而不会触发类型覆写错误。

    注意：Protocol 中的类型是"下界"，子类可以用更具体的类型（协变）。
    例如 Protocol 定义 wandb: WandbConfig | None，子类可以用 wandb: WandbConfig。
    """

    mode: "RunMode"
    env_cfg: "BaseEnvConfig"
    train_algo_cfg: "BaseAlgoConfig"
    eval_algo_cfg: "BaseAlgoConfig"
    wandb: "WandbConfig | None"
    algo_id: "AlgoId | None"  # 算法选择（可选）
    multi_algo_eval: "MultiAlgoEvalConfig | None"  # 多算法 Eval 配置（可选）

    def to_experiment(self) -> "ExperimentConfig": ...

    log_level: str


@dataclass
class HydraRunConfig(ABC):
    """
    Hydra 运行配置基类

    设计：直接包含 ExperimentConfig 的所有字段，to_experiment() 只需简单映射。

    子类需要：
    1. 定义实例属性：env_cfg, train_algo_cfg, eval_algo_cfg, wandb（可选）
    2. env_id 和 algo_id 会自动从 env_cfg 和选中的 algo_cfg 中获取

    示例：
    ```python
    @dataclass
    class Gamma999Config(HydraRunConfig):
        # ═══════ 实例属性：配置值 ═══════
        env_cfg: Gamma999EnvConfig = field(default_factory=Gamma999EnvConfig)
        train_algo_cfg: Gamma999TrainAlgoConfig = field(
            default_factory=Gamma999TrainAlgoConfig
        )
        eval_algo_cfg: Gamma999EvalAlgoConfig = field(
            default_factory=Gamma999EvalAlgoConfig
        )
        wandb: WandbConfig = field(default_factory=WandbConfig)

        # 不需要覆写 to_experiment()！父类已提供默认实现
    ```
    """

    # ════════════════════════════════════════════════════════════════
    # 实例属性（公共字段，不会被子类覆写）
    # ════════════════════════════════════════════════════════════════

    mode: RunMode = RunMode.TRAIN  # 运行模式：train/eval/render/sweep
    algo_id: "AlgoId | None" = None  # 算法选择（可通过命令行覆盖），None 表示使用 algo_cfg 的默认算法
    multi_algo_eval: "MultiAlgoEvalConfig | None" = None  # 多算法 Eval 配置（可选）
    log_level: str = "INFO"  # 日志级别：DEBUG/INFO/WARNING/ERROR/CRITICAL，默认 INFO

    # ════════════════════════════════════════════════════════════════
    # 子类必须定义的属性（不在基类定义，避免类型覆写问题）
    # ════════════════════════════════════════════════════════════════
    # env_cfg: BaseEnvConfig 的子类
    # train_algo_cfg: BaseAlgoConfig 的子类
    # eval_algo_cfg: BaseAlgoConfig 的子类
    # wandb: WandbConfig | None（可选）
    # sweep: SweepConfig | None（可选，mode=sweep 时使用）

    def to_experiment(self: "RunConfigProtocol") -> "ExperimentConfig":
        """
        转换为 ExperimentConfig

        默认实现：
        - 根据 mode 选择 train_algo_cfg 或 eval_algo_cfg
        - 从 env_cfg 和 algo_cfg 中自动获取 env_id 和 algo_id

        子类可以覆写此方法以实现更复杂的逻辑（如根据 mode 选择不同的 env_cfg）。

        注意：self 标注为 RunConfigProtocol，要求调用者必须具有 env_cfg、
        train_algo_cfg、eval_algo_cfg 属性。这些属性由子类定义，而非基类。

        :return: ExperimentConfig 实例
        """
        from mmarl.framework.core.configs.configs import ExperimentConfig, RunGroupConfig
        from mmarl.framework.core.configs.algo_id import AlgoId

        def _normalize_algo_id(algo_id: "AlgoId | str | None") -> "AlgoId | None":
            """将 algo_id 标准化为 AlgoId 枚举对象"""
            if algo_id is None:
                return None
            if isinstance(algo_id, AlgoId):
                return algo_id
            if isinstance(algo_id, str):
                # Hydra 命令行传递的是字符串，需要转换为枚举
                try:
                    return AlgoId[algo_id]  # 通过枚举名称查找，如 "HAPPO" -> AlgoId.HAPPO
                except KeyError:
                    # 如果通过名称找不到，尝试通过值查找
                    for algo in AlgoId:
                        if algo.value == algo_id or algo.name == algo_id:
                            return algo
                    raise ValueError(f"Invalid algo_id: {algo_id}")
            return algo_id  # type: ignore[return-value]

        # 根据 mode 选择 algo_cfg 和 env_cfg
        if self.mode == RunMode.TRAIN:
            algo_cfg = self.train_algo_cfg
            env_cfg = self.env_cfg
            # 训练时 algo_id 从 train_algo_cfg 获取
            effective_algo_id = getattr(algo_cfg, "algo_id")
        elif self.mode in [RunMode.EVAL, RunMode.EVAL_ONCE, RunMode.EVAL_EVERY]:
            # Eval 模式：优先使用 multi_algo_eval（如果定义了且 algo_id 不为 None）
            normalized_algo_id = _normalize_algo_id(self.algo_id)
            if self.multi_algo_eval is not None and normalized_algo_id is not None:
                algo_cfg = self.multi_algo_eval.get_by_algo(normalized_algo_id)
                effective_algo_id = normalized_algo_id
            else:
                algo_cfg = self.eval_algo_cfg
                effective_algo_id = normalized_algo_id or getattr(algo_cfg, "algo_id")
            
            # EVAL 模式：使用 eval_env_cfg（如果存在）
            env_cfg = getattr(self, "eval_env_cfg", self.env_cfg)
        else:
            algo_cfg = self.eval_algo_cfg
            env_cfg = getattr(self, "eval_env_cfg", self.env_cfg)
            normalized_algo_id = _normalize_algo_id(self.algo_id)
            effective_algo_id = normalized_algo_id or getattr(algo_cfg, "algo_id")

        # 从 env_cfg 中获取 env_id
        env_id = getattr(env_cfg, "env_id")

        # 获取 run_group（如果存在）
        run_group = getattr(self, "run_group", None)
        
        return ExperimentConfig(
            env_id=env_id,
            env_cfg=env_cfg,
            algo_id=effective_algo_id,
            algo_cfg=algo_cfg,
            wandb=self.wandb,
            run_group=run_group if run_group is not None else RunGroupConfig(),
        )


class StrictHydraRunConfig(HydraRunConfig):
    """
    StrictHydraRunConfig 是 HydraRunConfig 的子类，用于定义 to_experiment() 方法期望的属性结构。
    """

    mode: "RunMode"
    env_cfg: "BaseEnvConfig"
    train_algo_cfg: "BaseAlgoConfig"
    eval_algo_cfg: "BaseAlgoConfig"


@dataclass
class DebugSessionConfig:
    """
    调试会话配置

    用于 DEBUG_SESSION 模式，配置单 episode 调试会话的参数。
    """

    rank: int = 0  # 环境 rank（用于参数扫描，如斜坡角度）
    tensorboard_dir: str | None = "auto"  # TensorBoard 日志目录（"auto" 自动生成，"None" 不记录，字符串为自定义路径）
    max_steps: int = 1500  # 最大步数
