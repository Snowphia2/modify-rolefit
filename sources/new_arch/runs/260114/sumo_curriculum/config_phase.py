"""
SUMO Curriculum Phase Reward 配置

Phase Reward 版本：启用暂态奖励和扩展观测。
课程学习策略（30M 步）：
- 阶段 1 (0-10M)：无扰动 - 稳态学习
- 阶段 2 (10M-15M)：Small Surge - 每次注入 20-40 辆车
- 阶段 3 (15M-20M)：Large Surge - 每次注入 60-100 辆车
- 阶段 4-7 (20M-30M)：LaneClose 轮换（4 条 lane）
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.sumo_curriculum import SumoCurriculumEnv
from mmarl_custom.customized_envs.sumo_curriculum.exp_config import (
    SumoCurriculumConfig,
    SumoCurriculumTrainAlgoConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.configs.configs import (
    TrainConfig,
    EvalConfig,
    DeviceConfig,
    SeedConfig,
    ModelConfig,
    SweepConfig,
)
from mmarl.framework.core.configs.algo_configs import PPOParamConfig


@dataclass
class PhaseRewardTrainAlgoConfig(SumoCurriculumTrainAlgoConfig):
    """Phase Reward 训练算法配置（参考 max_reward 最佳配置）"""

    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            lr=0.01,  # 参考配置：0.01
            critic_lr=0.0005,
            hidden_sizes=[128, 128],
            activation_func="relu",
            use_feature_normalization=True,
            initialization_method="orthogonal_",
            gain=0.01,
            use_naive_recurrent_policy=False,
            use_recurrent_policy=False,
            recurrent_n=1,
            data_chunk_length=10,
            opti_eps=1e-5,
            weight_decay=0,
            std_x_coef=1,
            std_y_coef=0.5,
        )
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            share_param=True,  # MAPPO 关键差异：共享参数
            fixed_order=True,  # MAPPO 关键差异：固定顺序
            ppo_epoch=10,  # 参考配置：10
            actor_num_mini_batch=4,  # 参考配置：4
            clip_param=0.2,
            critic_epoch=5,
            critic_num_mini_batch=1,
            entropy_coef=0.01,
            value_loss_coef=1,
            use_max_grad_norm=True,
            max_grad_norm=10.0,
            use_gae=True,
            gamma=0.99,
            gae_lambda=0.95,
            use_huber_loss=True,
            use_policy_active_masks=True,
            huber_delta=10.0,
            action_aggregation="prod",
            use_clipped_value_loss=True,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=2_000_000,  # 参考配置：1M 步
            n_rollout_threads=10,  # 参考配置：10
            episode_length=720,  # 参考配置：719
            log_interval=1,  # 参考配置：1
            eval_interval=1,  # 参考配置：1
            use_valuenorm=True,
            use_linear_lr_decay=False,
            use_proper_time_limits=True,
        )
    )
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=10,
            eval_episodes=20,
        )
    )
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
            torch_threads=4,
        )
    )
    seed: SeedConfig = field(
        default_factory=lambda: SeedConfig(
            seed=1,
            seed_specify=True,
        )
    )


@dataclass
class RunConfig(SumoCurriculumConfig):
    """Phase Reward 运行配置（默认启用暂态奖励和扩展观测）"""

    train_algo_cfg: PhaseRewardTrainAlgoConfig = field(
        default_factory=PhaseRewardTrainAlgoConfig
    )
    mode: RunMode = RunMode.TRAIN
    sweep: SweepConfig = field(
        default_factory=lambda: SweepConfig(
            yaml_path="mappo_sweep.yaml",
            n_agents=8,
            agent_delay=1,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    SumoCurriculumEnv.run(cfg)


if __name__ == "__main__":
    main()
