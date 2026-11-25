"""
MultiWalker 暂态奖励环境

继承 multiwalker_transient 的 MultiWalkerEnv，
完整覆写 scroll_subroutine() 实现阶段化动态奖励。

关键设计：
1. 基于 mw_obs_fric.py 的原始奖励逻辑（walker shaping + forward）
2. 剔除 multiwalker_custom 中的角度相关奖励
3. 叠加阶段化动态奖励
"""



# 继承 multiwalker_transient 的环境（包含稳态判定和扩展观测）
from mmarl_custom.customized_envs.multiwalker_transient.overrides.mw_transient_env import (
    MultiWalkerEnv as TransientMultiWalkerEnv,
    BipedalWalker,
)

from .reward import PhaseAdaptiveRewardShaper, PhaseAdaptiveRewardConfig


class MultiWalkerEnv(TransientMultiWalkerEnv):
    """
    MultiWalker 暂态奖励环境

    在 TransientMultiWalkerEnv 基础上：
    - 完整覆写 scroll_subroutine()
    - 使用原始奖励（walker shaping + forward）
    - 剔除 multiwalker_custom 的角度奖励
    - 叠加阶段化动态奖励
    """

    def __init__(self, *args, **kwargs):
        """
        初始化环境，创建奖励整形器

        奖励配置可以通过 kwargs["reward_config"] 传入，格式为 dict 或 PhaseAdaptiveRewardConfig。
        地形起伏参数可以通过 kwargs["terrain_roughness"] 传入（由父类处理）。
        """
        # 提取奖励配置（如果有）
        reward_config_raw = kwargs.pop("reward_config", None)

        super().__init__(*args, **kwargs)

        # 创建阶段化奖励配置
        if reward_config_raw is None:
            reward_config = PhaseAdaptiveRewardConfig()
        elif isinstance(reward_config_raw, dict):
            # 从字典创建配置
            reward_config = PhaseAdaptiveRewardConfig(**reward_config_raw)
        elif isinstance(reward_config_raw, PhaseAdaptiveRewardConfig):
            reward_config = reward_config_raw
        else:
            raise ValueError(f"Invalid reward_config type: {type(reward_config_raw)}")

        # 创建阶段化奖励整形器
        self.reward_shaper = PhaseAdaptiveRewardShaper(reward_config)

    def _compute_extra_rewards(self) -> float:
        """
        Hook：计算阶段化动态奖励

        覆写父类方法，禁用角度奖励，使用阶段化动态奖励替代。
        """
        # 阶段化动态奖励（替代 multiwalker_custom 中的角度奖励）
        phase_reward = self.reward_shaper.compute(
            self.system_phase_code,
            self.angle_history,
            self.velocity_history,
        )
        return phase_reward


# 导出 BipedalWalker 以便 Interface 使用
__all__ = ["MultiWalkerEnv", "BipedalWalker"]
