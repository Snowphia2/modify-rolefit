"""
斜坡地形调试处理器示例

展示如何使用 MultiWalkerDebugHandler 进行调试。
"""

from mmarl.framework.envs.multiwalker.mmarl.debug import (
    MultiWalkerDebugHandler,
    DebugStepContext,
    DebugEpisodeContext,
)


class SlopeTerrainDebugHandler(MultiWalkerDebugHandler):
    """
    斜坡地形调试处理器
    
    收集每步的关键数据：
    - 包裹位置和角度
    - 奖励
    - 斜坡角度
    """

    def __init__(self):
        super().__init__()
        self.step_data = []
        self.episode_summaries = []

    def on_episode_start(self, ctx: DebugEpisodeContext) -> None:
        """Episode 开始时重置数据"""
        self.step_data = []
        print(f"\n=== Episode {ctx.episode_idx} 开始 ===")

    def on_step(self, ctx: DebugStepContext) -> None:
        """
        每步调用：收集数据并打印
        
        重点关注 rank=8 的情况（用户提到）。
        """
        # 使用基类提供的方法提取数据
        package = self.get_package_state(ctx)
        walkers = self.get_walker_states(ctx)
        slope_angle = self.get_current_slope_angle(ctx)

        # 打印关键信息
        if ctx.step_idx % 10 == 0:  # 每 10 步打印一次
            print(
                f"Step {ctx.step_idx:4d}: "
                f"package_x={package.x:7.2f}, "
                f"package_angle={package.angle:6.3f}, "
                f"slope={slope_angle:5.2f}°, "
                f"reward={ctx.rewards[0]:.4f}"
            )

        # 收集数据
        step_info = {
            "step": ctx.step_idx,
            "episode": ctx.episode_idx,
            "package_x": package.x,
            "package_y": package.y,
            "package_angle": package.angle,
            "package_angle_deg": self.get_package_angle_deg(ctx),
            "slope_angle": slope_angle,
            "reward": ctx.rewards[0],
            "walker_count": len(walkers),
        }

        # 添加 Walker 信息（如果有）
        if len(walkers) > 0:
            step_info["walker_0_x"] = walkers[0].x
            step_info["walker_0_y"] = walkers[0].y

        self.step_data.append(step_info)

        # 条件停止：运行 100 步后停止
        if ctx.step_idx >= 100:
            print("达到 100 步，停止运行")
            self.stop()

    def on_episode_end(self, ctx: DebugEpisodeContext) -> None:
        """Episode 结束时保存摘要"""
        print(
            f"Episode {ctx.episode_idx} 完成："
            f"共 {ctx.total_steps} 步，"
            f"总奖励 {ctx.total_reward:.2f}"
        )

        summary = {
            "episode": ctx.episode_idx,
            "total_steps": ctx.total_steps,
            "total_reward": ctx.total_reward,
            "step_data": self.step_data,
        }
        self.episode_summaries.append(summary)
