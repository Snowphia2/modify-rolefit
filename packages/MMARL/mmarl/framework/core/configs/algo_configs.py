"""
算法配置基类：为不同算法提供预配置的基类

设计原则：
- BaseMAPPOAlgoConfig: MAPPO 算法的默认配置
- BaseHAPPOAlgoConfig: HAPPO 算法的默认配置
- BaseHASACAlgoConfig: HASAC 算法的默认配置
- BaseMADDPGAlgoConfig: MADDPG 算法的默认配置
"""

from dataclasses import dataclass, field

from mmarl.framework.core.configs.configs import (
    BaseAlgoConfig,
    TrainConfig,
    EvalConfig,
    ModelConfig,
    AlgoParamConfig,
)
from mmarl.framework.core.configs.algo_id import AlgoId


# ==============================================
# 算法特定的参数配置类
# ==============================================


@dataclass
class PPOParamConfig(AlgoParamConfig):
    """PPO 算法参数配置（用于 MAPPO/HAPPO）"""

    ppo_epoch: int = 10
    critic_epoch: int = 5
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    actor_num_mini_batch: int = 1
    critic_num_mini_batch: int = 1
    entropy_coef: float = 0.01
    value_loss_coef: float = 1
    use_max_grad_norm: bool = True
    max_grad_norm: float = 10.0


@dataclass
class SACParamConfig(AlgoParamConfig):
    """SAC 算法参数配置（用于 HASAC）"""

    auto_alpha: bool = False
    alpha: float = 0.001
    alpha_lr: float = 0.0003
    buffer_size: int = 1000000
    batch_size: int = 1000
    polyak: float = 0.005
    n_step: int = 20


@dataclass
class SACModelConfig(ModelConfig):
    """SAC 模型配置（包含 final_activation_func）"""

    final_activation_func: str = "tanh"


@dataclass
class SACTrainConfig(TrainConfig):
    """SAC 训练配置（包含 warmup_steps, train_interval, update_per_train）"""

    warmup_steps: int = 10000
    train_interval: int = 50
    update_per_train: int = 1


@dataclass
class DDPGParamConfig(AlgoParamConfig):
    """DDPG/MADDPG 算法参数配置"""

    buffer_size: int = 1250  # 极小 buffer（~5 episodes），快速采样
    batch_size: int = 500
    polyak: float = 0.005
    expl_noise: float = 0.1  # MADDPG 特有：探索噪声
    n_step: int = 1  # MADDPG 默认 1（vs HASAC 的 20）


@dataclass
class DDPGTrainConfig(TrainConfig):
    """DDPG/MADDPG 训练配置（包含 warmup_steps, train_interval, update_per_train）"""

    warmup_steps: int = 50000  # 参考用户配置
    train_interval: int = 50
    update_per_train: int = 1


# ==============================================
# 算法配置基类
# ==============================================


@dataclass
class BaseMAPPOAlgoConfig(BaseAlgoConfig):
    """
    MAPPO 算法配置基类

    继承 BaseAlgoConfig，填充 MAPPO 的默认参数。
    使用 PPOParamConfig 作为 algo 字段，并设置 share_param=True, fixed_order=True。

    默认超参数基于实验调优结果：
    - ppo_epoch=5, actor_num_mini_batch=2
    - gamma=0.99, lr=0.001
    """

    algo_id: AlgoId = AlgoId.MAPPO  # type: ignore[assignment]

    model: ModelConfig = field(  # type: ignore[assignment]
        default_factory=lambda: ModelConfig(lr=0.001)
    )
    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            share_param=True,
            fixed_order=True,
            ppo_epoch=5,
            actor_num_mini_batch=2,
        )
    )


@dataclass
class BaseHAPPOAlgoConfig(BaseAlgoConfig):
    """
    HAPPO 算法配置基类

    继承 BaseAlgoConfig，填充 HAPPO 的默认参数。
    使用 PPOParamConfig 作为 algo 字段，并设置 share_param=False, fixed_order=False。
    """

    algo_id: AlgoId = AlgoId.HAPPO  # type: ignore[assignment]

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            share_param=False,
            fixed_order=False,
        )
    )


@dataclass
class BaseHASACAlgoConfig(BaseAlgoConfig):
    """
    HASAC 算法配置基类

    继承 BaseAlgoConfig，填充 HASAC 的默认参数。
    使用 SACParamConfig 作为 algo 字段，SACModelConfig 作为 model 字段，
    SACTrainConfig 作为 train 字段，并设置 share_param=False, fixed_order=False。
    """

    algo_id: AlgoId = AlgoId.HASAC  # type: ignore[assignment]

    train: SACTrainConfig = field(default_factory=SACTrainConfig)  # type: ignore[assignment]
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            n_eval_rollout_threads=20,
            eval_episodes=40,
        )
    )
    model: SACModelConfig = field(  # type: ignore[assignment]
        default_factory=lambda: SACModelConfig(
            hidden_sizes=[256, 256],
        )
    )
    algo: SACParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: SACParamConfig(
            share_param=False,
            fixed_order=False,
        )
    )


@dataclass
class BaseMADDPGAlgoConfig(BaseAlgoConfig):
    """
    MADDPG 算法配置基类

    继承 BaseAlgoConfig，填充 MADDPG 的默认参数。
    使用 DDPGParamConfig 作为 algo 字段，SACModelConfig 作为 model 字段，
    DDPGTrainConfig 作为 train 字段，并设置 share_param=False, fixed_order=True。
    """

    algo_id: AlgoId = AlgoId.MADDPG  # type: ignore[assignment]

    train: DDPGTrainConfig = field(default_factory=DDPGTrainConfig)  # type: ignore[assignment]
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            n_eval_rollout_threads=15,
            eval_episodes=15,
        )
    )
    model: SACModelConfig = field(  # type: ignore[assignment]
        default_factory=lambda: SACModelConfig(
            hidden_sizes=[128, 128],
        )
    )
    algo: DDPGParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: DDPGParamConfig(
            share_param=False,
            fixed_order=True,  # MADDPG 默认固定顺序
        )
    )


# ════════════════════════════════════════════════════════════════
# Eval 配置基类（预配置的评估参数）
# ════════════════════════════════════════════════════════════════


@dataclass
class BaseMAPPOEvalConfig(BaseMAPPOAlgoConfig):
    """
    MAPPO 评估配置基类

    继承 BaseMAPPOAlgoConfig，预配置评估参数。
    环境层可通过 Hydra 命令行或工厂函数自定义 eval 参数。
    """

    eval: EvalConfig = field(  # type: ignore[assignment]
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=15,
            eval_episodes=15,
        )
    )


@dataclass
class BaseHAPPOEvalConfig(BaseHAPPOAlgoConfig):
    """
    HAPPO 评估配置基类

    继承 BaseHAPPOAlgoConfig，预配置评估参数。
    环境层可通过 Hydra 命令行或工厂函数自定义 eval 参数。
    """

    eval: EvalConfig = field(  # type: ignore[assignment]
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=15,
            eval_episodes=15,
        )
    )


@dataclass
class BaseHASACEvalConfig(BaseHASACAlgoConfig):
    """
    HASAC 评估配置基类

    继承 BaseHASACAlgoConfig，预配置评估参数。
    环境层可通过 Hydra 命令行或工厂函数自定义 eval 参数。
    """

    eval: EvalConfig = field(  # type: ignore[assignment]
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=15,
            eval_episodes=15,
        )
    )
    # 显式设置 algo 字段，确保包含所有 SAC 参数（包括 polyak）
    algo: SACParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: SACParamConfig(
            share_param=False,
            fixed_order=False,
        )
    )


@dataclass
class BaseMADDPGEvalConfig(BaseMADDPGAlgoConfig):
    """
    MADDPG 评估配置基类

    继承 BaseMADDPGAlgoConfig，预配置评估参数。
    环境层可通过 Hydra 命令行或工厂函数自定义 eval 参数。
    """

    eval: EvalConfig = field(  # type: ignore[assignment]
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=15,
            eval_episodes=15,
        )
    )
    # 显式设置 algo 字段，确保包含所有 DDPG 参数（包括 polyak）
    algo: DDPGParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: DDPGParamConfig(
            share_param=False,
            fixed_order=True,
        )
    )


# ════════════════════════════════════════════════════════════════
# 多算法 Eval 配置容器
# ════════════════════════════════════════════════════════════════


@dataclass
class MultiAlgoEvalConfig:
    """
    多算法 Eval 配置容器

    包含所有算法的 eval 配置，通过 get_by_algo() 根据 algo_id 获取对应配置。
    框架层统一定义，环境层直接复用。

    环境层可以通过以下方式自定义 eval 参数：
    1. Hydra 命令行覆盖：multi_algo_eval.mappo.eval.n_eval_rollout_threads=20
    2. 工厂函数传入自定义 EvalConfig：
       multi_algo_eval: MultiAlgoEvalConfig = field(default_factory=lambda: MultiAlgoEvalConfig(
           mappo=BaseMAPPOEvalConfig(eval=EvalConfig(n_eval_rollout_threads=20, ...)),
           ...
       ))
    """

    mappo: BaseMAPPOEvalConfig = field(default_factory=BaseMAPPOEvalConfig)
    happo: BaseHAPPOEvalConfig = field(default_factory=BaseHAPPOEvalConfig)
    hasac: BaseHASACEvalConfig = field(default_factory=BaseHASACEvalConfig)
    maddpg: BaseMADDPGEvalConfig = field(default_factory=BaseMADDPGEvalConfig)

    def get_by_algo(self, algo_id: AlgoId) -> BaseAlgoConfig:
        """
        根据 algo_id 获取对应的 eval 配置

        :param algo_id: 算法标识符
        :return: 对应的算法配置
        :raises ValueError: 如果 algo_id 不支持
        """
        mapping = {
            AlgoId.MAPPO: self.mappo,
            AlgoId.HAPPO: self.happo,
            AlgoId.HASAC: self.hasac,
            AlgoId.MADDPG: self.maddpg,
        }
        if algo_id not in mapping:
            raise ValueError(f"Unsupported algo_id for multi-algo eval: {algo_id}")
        return mapping[algo_id]
