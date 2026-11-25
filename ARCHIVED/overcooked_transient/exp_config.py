"""
Overcooked Transient 默认配置

提供统一的配置类，用于 Hydra 和转换为 ExperimentConfig。
支持订单激增事件和课程学习。
"""

from dataclasses import dataclass, field
from typing import Any, ClassVar

from mmarl.framework.core.configs import (
    WandbConfig,
    CheckpointConfig,
)
from mmarl.framework.core.hydra_config import HydraRunConfig
from mmarl.framework.envs.overcooked.mmarl.config import OvercookedEnvConfig
from mmarl.framework.core.env.env_id import EnvId
from mmarl.framework.core.algo_configs import AlgoId
from mmarl.framework.core.env.playbooks import PlaybookSpec

# 导入 Playbook 参数
from .overrides import (
    OvercookedCurriculumParams,
    OvercookedStageParams,
    OvercookedEventType,
)

# 导入 baseline 的优化配置
from mmarl_custom.customized_envs.overcooked_baseline.exp_config import (
    OvercookedBaselineTrainAlgoConfig,
    OvercookedBaselineEvalAlgoConfig,
)
from mmarl.framework.core.configs import (
    EvalConfig,
)


# ════════════════════════════════════════════════════════════════
# 环境配置
# ════════════════════════════════════════════════════════════════


class OvercookedTransientEnvConfig(OvercookedEnvConfig):
    """
    Overcooked Transient 环境配置

    继承 OvercookedEnvConfig，添加课程学习 Playbook。
    """

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        # 基础配置
        self.layout_name = "cramped_room"
        self.horizon = 400
        self.max_cycles = 400

        # 使用默认 Metrics（暂时为空，后续可以添加）
        self.metric_cfgs = self.get_default_metric_specs()

        # ════════════════════════════════════════════════════════════════
        # Playbook 配置：使用课程学习 Playbook
        #
        # 课程学习策略（总训练 2M 步）：
        # - Stage 1 (0-500k): 无扰动，基础训练
        # - Stage 2 (500k-1M): 轻度订单激增（1-2 个 bonus order）
        # - Stage 3 (1M-1.5M): 中度订单激增（2-3 个 bonus order）
        # - Stage 4 (1.5M-2M): 重度订单激增（3 个 bonus order + 更高倍数）
        #
        # 扰动控制逻辑：
        # - min_trigger_step=50: episode 中最早触发步数（episode 共 400 步）
        # - disturbance_duration=100: 扰动持续 100 步（确保在 episode 结束前恢复）
        # - trigger_prob=0.004: 每步触发概率（1000 步内约 1-2 次）
        # ════════════════════════════════════════════════════════════════
        self.playbook_specs = [
            PlaybookSpec(
                name="overcooked_curriculum",
                impl_id="custom.overcooked.curriculum",
                params=OvercookedCurriculumParams(
                    stages=[
                        # Stage 2: 轻度订单激增
                        OvercookedStageParams(
                            start_step=500_000,
                            end_step=1_000_000,
                            event_type=OvercookedEventType.ORDER_SURGE,
                            trigger_prob=0.004,
                            bonus_order_count_min=1,
                            bonus_order_count_max=2,
                            order_bonus_multiplier=2.0,
                        ),
                        # Stage 3: 中度订单激增
                        OvercookedStageParams(
                            start_step=1_000_000,
                            end_step=1_500_000,
                            event_type=OvercookedEventType.ORDER_SURGE,
                            trigger_prob=0.004,
                            bonus_order_count_min=2,
                            bonus_order_count_max=3,
                            order_bonus_multiplier=2.0,
                        ),
                        # Stage 4: 重度订单激增
                        OvercookedStageParams(
                            start_step=1_500_000,
                            end_step=2_000_000,
                            event_type=OvercookedEventType.ORDER_SURGE,
                            trigger_prob=0.004,
                            bonus_order_count_min=3,
                            bonus_order_count_max=3,
                            order_bonus_multiplier=3.0,  # 更高的奖励倍数
                        ),
                    ],
                    min_trigger_step=50,  # episode 中最早触发步数（episode 共 400 步）
                    disturbance_duration=100,  # 扰动持续 100 步（确保在 episode 结束前恢复）
                    bonus_order_count_min=1,
                    bonus_order_count_max=3,
                    order_bonus_multiplier=2.0,
                ),
            ),
        ]


# ════════════════════════════════════════════════════════════════
# 算法配置（继承 baseline 的优化配置）
# ════════════════════════════════════════════════════════════════


@dataclass
class OvercookedTransientTrainAlgoConfig(OvercookedBaselineTrainAlgoConfig):
    """训练算法配置（继承 baseline 的优化配置）"""

    pass


@dataclass
class OvercookedTransientEvalAlgoConfig(OvercookedBaselineEvalAlgoConfig):
    """评估算法配置（继承 baseline 的优化配置）"""

    eval = EvalConfig(
        use_eval=True,
        n_eval_rollout_threads=1,
        eval_episodes=5,
    )
    pass


# ════════════════════════════════════════════════════════════════
# Hydra 配置类（使用嵌套结构）
# ════════════════════════════════════════════════════════════════


@dataclass
class OvercookedTransientConfig(HydraRunConfig):
    """
    Overcooked Transient 默认配置类（嵌套结构）

    支持课程学习和订单激增事件。
    继承 baseline 的优化超参数。

    命令行覆盖示例：
    - env_cfg.layout_name=asymmetric_advantages
    - env_cfg.horizon=500
    - train_algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """

    # ════════════════════════════════════════════════════════════════
    # 类变量：配置类型（父类 to_experiment() 使用）
    # ════════════════════════════════════════════════════════════════
    _train_algo_cfg_cls: ClassVar = OvercookedTransientTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = OvercookedTransientEvalAlgoConfig
    _env_id: ClassVar = EnvId.OVERCOOKED
    _algo_id: ClassVar = AlgoId.MAPPO

    # ════════════════════════════════════════════════════════════════
    # 实例属性：配置值
    # ════════════════════════════════════════════════════════════════

    # 环境配置（嵌套，使用 dataclass 版本）
    env_cfg: OvercookedTransientEnvConfig = field(
        default_factory=OvercookedTransientEnvConfig
    )

    # 算法配置（嵌套，直接存储 Train/Eval 实例）
    train_algo_cfg: OvercookedTransientTrainAlgoConfig = field(
        default_factory=OvercookedTransientTrainAlgoConfig
    )
    eval_algo_cfg: OvercookedTransientEvalAlgoConfig = field(
        default_factory=OvercookedTransientEvalAlgoConfig
    )

    # Wandb 配置（嵌套）
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-overcooked",
            group="transient",
            tags=["overcooked", "transient", "curriculum"],
            sync_tensorboard=True,
        )
    )

    # Checkpoint 配置（eval/render 使用）
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            from_experiment=None,
            path=None,
        )
    )

    # 注意：Override 配置通过 overrides/ 目录自动加载，无需在此声明
    # OverrideConfig 会在 Entrypoint 初始化时通过 load_overrides() 自动加载

    # to_experiment() 使用父类默认实现，无需覆写
