"""
TerrainRewardSummary：生成 terrain config 与 reward 的关联报告

从 Logger 的 test_data 中获取 terrain_params，与 eval_episode_rewards 关联，
生成格式化的报告输出。
"""

from dataclasses import dataclass
from mmarl.framework.core.env.summaries import BaseSummary, BaseSummaryParams
import numpy as np


@dataclass
class TerrainRewardSummaryParams(BaseSummaryParams):
    """地形-奖励关联报告参数"""
    pass


class TerrainRewardSummary(BaseSummary):
    """生成 terrain config 与 reward 的关联报告"""
    
    def generate(self, logger, ctx) -> str | None:
        """
        生成报告内容
        
        :param logger: Logger 实例，可访问 test_data, eval_episode_rewards 等
        :param ctx: 上下文信息（如 eval_episode 数量等）
        :return: 格式化的报告字符串，或 None 跳过
        """
        # 从 logger.test_data 获取数据
        terrain_params = getattr(logger, "test_data", {}).get("terrain_params", [])
        rewards = logger.eval_episode_rewards
        
        if not terrain_params or len(rewards) == 0:
            return None
        
        # 生成报告
        lines = []
        lines.append("\n" + "=" * 80)
        lines.append("Reward 详情（关联到 Terrain Config）")
        lines.append("=" * 80)
        
        min_len = min(len(rewards), len(terrain_params))
        for idx in range(min_len):
            reward_val = rewards[idx]
            reward = float(np.mean(reward_val)) if isinstance(reward_val, np.ndarray) else float(reward_val)
            
            terrain_info = terrain_params[idx]
            rank = int(terrain_info.get("rank", 0))
            angle = terrain_info.get("angle", None)
            length = terrain_info.get("slope_length", None)
            
            angle_str = f"{float(angle):5.1f}°" if angle is not None else "N/A"
            length_str = f"{int(length):3d} steps" if length is not None else "N/A"
            
            lines.append(
                f"Episode {idx + 1:2d} | Rank {rank:2d} | "
                f"Angle={angle_str:>8s} | Length={length_str:>10s} | "
                f"Reward={reward:>12.4f}"
            )
        
        # 如果有额外的 rewards 没有对应的 terrain 信息
        if len(rewards) > len(terrain_params):
            for idx in range(len(terrain_params), len(rewards)):
                reward_val = rewards[idx]
                reward = float(np.mean(reward_val)) if isinstance(reward_val, np.ndarray) else float(reward_val)
                lines.append(
                    f"Episode {idx + 1:2d} | Rank ? | "
                    f"Angle=N/A | Length=N/A | "
                    f"Reward={reward:>12.4f}"
                )
        
        lines.append("=" * 80 + "\n")
        return "\n".join(lines)
