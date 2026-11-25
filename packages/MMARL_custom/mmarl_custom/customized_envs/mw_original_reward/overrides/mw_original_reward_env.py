"""
MultiWalker 原版 Reward 环境：覆写 scroll_subroutine

继承自 multiwalker_custom，移除额外的 reward 项（pkg_angle_delta 和 pkg_angle 惩罚），
恢复原版 PettingZoo MultiWalker 的 reward 设计。
"""


from mmarl.framework.envs.multiwalker.harl.multiwalker_base_env import (
    MultiWalkerEnvBase,
)


class MultiWalkerOriginalRewardEnv(MultiWalkerEnvBase):
    """
    自定义 MultiWalkerEnv：使用原版 reward 设计

    继承 MultiWalkerEnvBase，通过覆写 _compute_extra_rewards 禁用角度奖励，
    恢复原版 PettingZoo MultiWalker 的 reward 设计。

    保留原版 reward：
    - Walker shaping: -5.0 * abs(walker_obs[0])
    - Package shaping: forward_reward * 130 * package.position.x / SCALE

    移除 multiwalker_custom 中添加的额外奖励：
    - pkg_angle_delta 奖励（角度变化奖励）
    - pkg_angle 惩罚（角度绝对值惩罚）
    """

    def _compute_extra_rewards(self) -> float:
        """
        Hook：禁用额外奖励

        返回 0 以禁用父类的角度奖励，恢复原版 PettingZoo MultiWalker 设计。
        """
        return 0.0
