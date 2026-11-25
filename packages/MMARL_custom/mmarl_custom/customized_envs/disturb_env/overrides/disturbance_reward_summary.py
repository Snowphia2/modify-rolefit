"""
DisturbanceRewardSummary：生成扰动参数与 reward 的关联报告

从 Logger 的 test_data 中获取扰动参数，与 eval_episode_rewards 关联，
生成格式化的报告输出。
"""

from dataclasses import dataclass
from mmarl.framework.core.env.plugins.optional.summaries import BaseSummary, BaseSummaryParams
import numpy as np


@dataclass
class DisturbanceRewardSummaryParams(BaseSummaryParams):
    """扰动-奖励关联报告参数"""

    pass


class DisturbanceRewardSummary(BaseSummary):
    """生成扰动参数与 reward 的关联报告"""

    def generate(self, logger, ctx) -> str | None:
        """
        生成报告内容

        :param logger: Logger 实例，可访问 test_data, eval_episode_rewards 等
        :param ctx: 上下文信息（如 eval_episode 数量等）
        :return: 格式化的报告字符串，或 None 跳过
        """
        # 从 logger.test_data 获取数据
        disturbance_params = getattr(logger, "test_data", {}).get(
            "disturbance_params", []
        )
        rewards = logger.eval_episode_rewards

        if not disturbance_params or len(rewards) == 0:
            return None

        # 生成报告
        lines = []
        lines.append("\n" + "=" * 80)
        lines.append("Reward 详情（关联到扰动参数）")
        lines.append("=" * 80)

        min_len = min(len(rewards), len(disturbance_params))
        for idx in range(min_len):
            reward_val = rewards[idx]
            reward = (
                float(np.mean(reward_val))
                if isinstance(reward_val, np.ndarray)
                else float(reward_val)
            )

            disturbance_info = disturbance_params[idx]
            rank = int(disturbance_info.get("rank", 0))
            friction = disturbance_info.get("friction", None)
            mass = disturbance_info.get("mass", None)

            friction_str = f"{float(friction):5.2f}" if friction is not None else "N/A"
            mass_str = f"{float(mass):5.2f}" if mass is not None else "N/A"

            lines.append(
                f"Episode {idx + 1:2d} | Rank {rank:2d} | "
                f"Friction={friction_str:>6s} | Mass={mass_str:>6s} | "
                f"Reward={reward:>12.4f}"
            )

        # 如果有额外的 rewards 没有对应的扰动信息
        if len(rewards) > len(disturbance_params):
            for idx in range(len(disturbance_params), len(rewards)):
                reward_val = rewards[idx]
                reward = (
                    float(np.mean(reward_val))
                    if isinstance(reward_val, np.ndarray)
                    else float(reward_val)
                )
                lines.append(
                    f"Episode {idx + 1:2d} | Rank ? | "
                    f"Friction=N/A | Mass=N/A | "
                    f"Reward={reward:>12.4f}"
                )

        lines.append("=" * 80 + "\n")
        return "\n".join(lines)

