"""
配置类抽象：定义实验配置的层次结构

设计原则：
- BaseEnvConfig: 承载所有环境侧配置（env_parameters, metric_cfgs, playbook_cfgs）
- BaseAlgoConfig: 承载所有算法/训练侧配置（seed, n_threads, lr, steps 等）
- ExperimentConfig: 顶层组合体，只负责组合 env_id/env_cfg 和 algo_id/algo_cfg
"""

from abc import ABC
from dataclasses import asdict, dataclass, field
from typing import Any, TYPE_CHECKING
from pathlib import Path

if TYPE_CHECKING:
    from mmarl.framework.core.env import EnvId
    from mmarl.framework.core.configs.algo_id import AlgoId
    from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
    from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
    from mmarl.framework.core.env.plugins.optional.summaries import SummarySpec
else:
    # 运行时导入以避免循环依赖
    EnvId = Any
    AlgoId = Any
    MetricSpec = Any
    PlaybookSpec = Any
    SummarySpec = Any


# ==============================================
# 嵌套配置类（用于 BaseAlgoConfig）
# ==============================================


@dataclass
class SeedConfig:
    """随机种子配置"""

    seed_specify: bool = True
    seed: int = 1


@dataclass
class DeviceConfig:
    """设备配置"""

    cuda: bool = False
    cuda_deterministic: bool = False
    torch_threads: int = 4


@dataclass
class RunGroupConfig:
    """
    Run Group 配置

    控制结果目录的生成逻辑。默认自动生成时间戳路径。

    格式：YYMMDD/HHmm/ss-mmm-{env_name}
    例如：251217/1530/42-158-pettingzoo_mw
    """

    # 完全手动指定路径（高级用法，覆盖自动生成）
    manual_path: str | None = None


@dataclass
class CheckpointConfig:
    """
    Checkpoint 配置

    提供四种方式指定 checkpoint 路径：
    1. path: 显式指定绝对路径
    2. run: wandb run name 格式（本地优先，不存在则从 wandb 下载）
    3. from_experiment: 从训练实验名自动查找（推荐）
    4. relative_path: 相对于 results 目录的路径

    优先级：path > run > from_experiment > relative_path
    """

    # 方式1：显式指定绝对路径
    path: str | None = None

    # 方式2：wandb run name 格式
    # 格式：MMDD-HHmm-ss-mmm-{env_name}[-mnemonic]
    # 例如：0104-1839-10-536-pettingzoo_mw-multiwalker_transient_reward
    # 先尝试本地查找（按时间戳匹配），如果本地不存在则从 wandb 下载
    run: str | None = None

    # 方式2 的补充：指定模型所在的 wandb project（用于跨 project 下载）
    # 如果模型不在当前配置的 wandb.project 中，需要指定此字段
    # 格式：project（例如：other-project）
    wandb_specific_project: str | None = None

    # 方式3：从训练实验名自动查找（推荐）
    from_experiment: str | None = None  # 例如 "251216_baseline99"
    seed: int | None = None  # 指定 seed，None 则选择第一个（已废弃，保留兼容性）

    # 方式4：相对路径（相对于 results 目录）
    relative_path: str | None = None

    def resolve_path(self, current_experiment_dir: "Path") -> "Path":
        """
        解析 checkpoint 路径

        逻辑：
        1. 如果指定了 path，直接返回
        2. 如果指定了 run，先本地查找，不存在则从 wandb 下载
        3. 如果指定了 from_experiment，在兄弟目录查找
        4. 自动找最新的 run_group 下的 train/models/

        :param current_experiment_dir: 当前实验目录路径
        :return: checkpoint 模型目录路径
        :raises ValueError: 如果无法解析路径
        """
        from pathlib import Path

        if self.path:
            return Path(self.path)

        if self.run:
            from mmarl.framework.core.runtime.plugins.core.checkpoint_resolver.checkpoint_resolver import (
                resolve_checkpoint_from_run,
            )

            results_base_dir = current_experiment_dir.parent / "results"
            return resolve_checkpoint_from_run(
                self.run,
                results_base_dir,
                wandb_specific_project=self.wandb_specific_project,
            )

        if self.from_experiment:
            # 在兄弟目录查找
            experiments_dir = current_experiment_dir.parent
            target_exp_dir = experiments_dir / self.from_experiment

            if not target_exp_dir.exists():
                raise ValueError(
                    f"Experiment not found: {self.from_experiment} "
                    f"(searched in {experiments_dir})"
                )

            # 查找最新的 run_group
            results_dir = target_exp_dir / "results"
            if not results_dir.exists():
                raise ValueError(
                    f"No results directory found in experiment: {self.from_experiment}"
                )

            # 遍历 YYMMDD/HHmm/ 找到最新的 run_group
            latest_run_group: Path | None = None
            latest_time: float = 0.0

            for date_dir in sorted(results_dir.iterdir(), reverse=True):
                if not date_dir.is_dir():
                    continue
                for time_dir in sorted(date_dir.iterdir(), reverse=True):
                    if not time_dir.is_dir():
                        continue
                    for run_group_dir in sorted(time_dir.iterdir(), reverse=True):
                        if not run_group_dir.is_dir():
                            continue
                        train_dir = run_group_dir / "train"
                        models_dir = train_dir / "models"
                        if models_dir.exists():
                            # 使用目录修改时间作为"最新"的判断
                            mtime = models_dir.stat().st_mtime
                            if mtime > latest_time:
                                latest_time = mtime
                                latest_run_group = models_dir

            if latest_run_group is None:
                raise ValueError(
                    f"No checkpoint found in experiment: {self.from_experiment}"
                )

            return latest_run_group

        if self.relative_path:
            # 相对路径（相对于 results 目录）
            results_dir = current_experiment_dir / "results"
            return results_dir / self.relative_path

        raise ValueError(
            "Must specify either 'path', 'run', 'from_experiment', or 'relative_path'"
        )


@dataclass
class SweepConfig:
    """
    Sweep 超参数搜索配置

    用于 wandb sweep 的配置，支持：
    - 初始化 sweep（读取 yaml 配置文件）
    - 并发启动多个 agents
    - 复用已有的 sweep_id

    使用示例：
    ```bash
    # 完整流程（初始化 + 启动 agents）
    uv run -m ... mode=sweep sweep.n_agents=8

    # 只启动 agents（使用已有 sweep_id）
    uv run -m ... mode=sweep sweep.sweep_id=entity/project/abc123
    ```
    """

    # sweep yaml 文件路径（相对于 config.py）
    yaml_path: str | None = None

    # 并发 agent 数量
    n_agents: int = 4

    # agent 启动间隔（秒），避免资源竞争
    agent_delay: int = 1

    # 已有的 sweep_id（跳过初始化，直接启动 agents）
    sweep_id: str | None = None


@dataclass
class TrainConfig:
    """
    训练配置

    注意：训练模式不包含 model_dir（checkpoint 加载）。
    如果需要从 checkpoint 继续训练，应该使用专门的恢复训练流程。
    """

    n_rollout_threads: int = 20
    num_env_steps: int = 40000000
    episode_length: int = 200
    log_interval: int = 5
    eval_interval: int = 10
    use_valuenorm: bool = True
    use_linear_lr_decay: bool = False
    use_proper_time_limits: bool = True


@dataclass
class EvalConfig:
    """
    评估配置

    注意：eval 模式必须指定 checkpoint（通过 BaseEvalEntrypoint 注入）。
    BaseEvalEntrypoint 会自动将 checkpoint 路径同步到 algo_args["train"]["model_dir"]。
    """

    use_eval: bool = True
    n_eval_rollout_threads: int = 10
    eval_episodes: int = 20


@dataclass
class RenderConfig:
    """渲染配置"""

    use_render: bool = False
    render_episodes: int = 14
    render_mode: str = "rgb_array"  # 渲染模式，固定为 rgb_array
    n_render_threads: int = 16  # 并行 render 环境数量（1 = 串行模式）


@dataclass
class ModelConfig:
    """模型配置"""

    hidden_sizes: list[int] = field(default_factory=lambda: [128, 128])
    activation_func: str = "relu"
    use_feature_normalization: bool = True
    initialization_method: str = "orthogonal_"
    gain: float = 0.01
    use_naive_recurrent_policy: bool = False
    use_recurrent_policy: bool = False
    recurrent_n: int = 1
    data_chunk_length: int = 10
    lr: float = 0.0005
    critic_lr: float = 0.0005
    opti_eps: float = 1e-5
    weight_decay: float = 0
    std_x_coef: float = 1
    std_y_coef: float = 0.5


@dataclass
class AlgoParamConfig:
    """算法参数配置（基类，子类可扩展）"""

    # ppo parameters
    # number of epochs for actor update
    ppo_epoch: int = 5
    # number of epochs for critic update
    critic_epoch: int = 5
    # whether to use clipped value loss
    use_clipped_value_loss: bool = True
    # clip parameter
    clip_param: float = 0.2
    # number of mini-batches per epoch for actor update
    actor_num_mini_batch: int = 1
    # number of mini-batches per epoch for critic update
    critic_num_mini_batch: int = 1
    # coefficient for entropy term in actor loss
    entropy_coef: float = 0.01
    # coefficient for value loss
    value_loss_coef: float = 1
    # whether to clip gradient norm
    use_max_grad_norm: bool = True
    # max gradient norm
    max_grad_norm: float = 10.0
    # whether to use Generalized Advantage Estimation (GAE)
    use_gae: bool = True
    # discount factor
    gamma: float = 0.99
    # GAE lambda
    gae_lambda: float = 0.95
    # whether to use huber loss
    use_huber_loss: bool = True
    # whether to use policy active masks
    use_policy_active_masks: bool = True
    # huber delta
    huber_delta: float = 10.0
    # method of aggregating the probability of multi-dimensional actions, choose from prod, mean
    action_aggregation: str = "prod"
    # whether to share parameter among actors
    share_param: bool = True
    # whether to use a fixed optimisation order
    fixed_order: bool = True


@dataclass
class LoggerConfig:
    """日志配置"""

    log_dir: str = "./results"


# ==============================================
# Wandb 配置
# ==============================================


@dataclass
class MetricDefinition:
    """
    Wandb 指标定义

    summary 字段使用字符串类型（wandb API 期望字符串），
    值应该来自 WandbSummaryType Enum。
    """

    name: str
    summary: str = "last"  # 值应该来自 WandbSummaryType Enum


@dataclass
class WandbConfig:
    """Wandb 实验跟踪配置"""

    enabled: bool = False
    project: str = "mmarl"
    group: str = "default"
    name: str = ""  # run 名称，空字符串表示使用 wandb 自动生成
    tags: list[str] = field(default_factory=list)
    sync_tensorboard: bool = True
    metric_definitions: list[MetricDefinition] = field(default_factory=list)
    metric_prefix: str = "metric/"  # Metric 自动同步时的前缀


@dataclass
class BaseEnvConfig(ABC):
    """
    环境配置基类

    负责所有环境侧配置，包括：
    - env_parameters: 环境本身的结构参数
    - metric_cfgs: 该环境下启用的 metric 及其参数
    - playbook_specs: 每个 playbook 对应一组事件脚本
    - summary_specs: 每个 summary 对应一个 eval 报告生成器
    """

    metric_cfgs: list[MetricSpec] = field(default_factory=list)
    playbook_specs: list[PlaybookSpec] = field(default_factory=list)
    eval_playbook_specs: list[PlaybookSpec] | None = None
    summary_specs: list[SummarySpec] = field(default_factory=list)

    def get_interface_class(self) -> type[Any] | None:
        """实例配置选择环境接口；默认保留原工厂/Override行为。"""
        return None

    def get_episode_length(self) -> int:
        """
        获取环境的 episode_length（用于同步 algo_cfg.train.episode_length）

        默认实现：返回 max_cycles
        子类可以覆写此方法以实现自定义逻辑（如 SUMO 使用 max_cycles - 1）

        :return: episode_length 值
        :raises NotImplementedError: 如果环境没有定义 max_cycles 且未覆写此方法
        """
        max_cycles = getattr(self, "max_cycles", None)
        if max_cycles is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} 必须定义 max_cycles 字段或覆写 get_episode_length() 方法"
            )
        return int(max_cycles)

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        默认实现：使用 dataclasses.asdict 将配置转换为字典。
        子类可以覆写此方法以实现自定义的转换逻辑（如 MultiWalker 需要将 disturbs 放入 custom 字典）。

        :return: HARL env_args 字典
        """
        return asdict(self)


@dataclass
class BaseAlgoConfig(ABC):
    """
    算法配置基类

    负责所有算法/训练侧配置，使用嵌套的 Config 类组织参数。
    """

    seed: SeedConfig = field(default_factory=SeedConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    algo: AlgoParamConfig = field(default_factory=AlgoParamConfig)
    logger: LoggerConfig = field(default_factory=LoggerConfig)

    def to_harl_algo_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 algo 配置结构

        默认实现：使用 dataclasses.asdict 将配置转换为字典。
        子类可以覆写此方法以实现自定义的转换逻辑。

        :return: HARL algo_args 字典
        """
        return asdict(self)


@dataclass
class ExperimentConfig:
    """
    实验配置顶层组合体

    只负责组合 env_id/env_cfg 和 algo_id/algo_cfg，不包含其他细节。
    metric/event/playbook 等全部归属到 env_cfg 中。
    """

    env_id: EnvId
    env_cfg: BaseEnvConfig

    algo_id: AlgoId
    algo_cfg: BaseAlgoConfig

    wandb: WandbConfig | None = None

    # ✨ Run Group 配置：控制结果目录的组织方式
    run_group: RunGroupConfig = field(default_factory=RunGroupConfig)
