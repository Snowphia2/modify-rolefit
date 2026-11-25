"""
斜坡地形调试脚本

使用 DebugSession 进行脚本化调试：
- 支持 VSCode Debugger 断点调试
- 自动记录到 TensorBoard（标量 + 渲染帧）
- 指定 rank 运行（如 rank=8 对应 4 度斜坡）

使用方法：
1. 修改下面的 checkpoint_path 和 rank
2. 运行：uv run python sources/new_arch/runs/260124/slope_debug/debug_script.py
3. 查看 TensorBoard：tensorboard --logdir=./tb_logs/debug_rank8
"""

from mmarl.framework.core.runtime.plugins.optional.debug import DebugSession
from mmarl_custom.customized_envs.multiwalker_slope_terrain import (
    MultiWalkerSlopeTerrainEnv,
    SlopeTerrainRunConfig,
)


def main():
    """主函数：创建调试会话并运行"""
    # ════════════════════════════════════════════════════════════════
    # 配置参数
    # ════════════════════════════════════════════════════════════════
    checkpoint_path = "/path/to/models"  # 修改为实际的 checkpoint 路径
    rank = 8  # 指定 rank（0-29，对应 0.5°-15° 斜坡）
    tensorboard_dir = f"./tb_logs/debug_rank{rank}"

    # ════════════════════════════════════════════════════════════════
    # 创建调试会话
    # ════════════════════════════════════════════════════════════════
    print(f"创建调试会话（rank={rank}）...")
    session = DebugSession.create(
        customized_env_cls=MultiWalkerSlopeTerrainEnv,
        config=SlopeTerrainRunConfig(),
        checkpoint_path=checkpoint_path,
        rank=rank,
        tensorboard_dir=tensorboard_dir,
    )

    # ════════════════════════════════════════════════════════════════
    # 方式1：自动运行完整 episode（推荐用于快速测试）
    # ════════════════════════════════════════════════════════════════
    print("\n=== 方式1：自动运行完整 episode ===")
    summary = session.run_episode(max_steps=1500)
    print(
        f"Episode 完成：{summary['total_steps']} 步，总奖励 {summary['total_reward']:.2f}"
    )

    # ════════════════════════════════════════════════════════════════
    # 方式2：手动逐步执行（推荐用于 VSCode Debugger 断点调试）
    # ════════════════════════════════════════════════════════════════
    print("\n=== 方式2：手动逐步执行（可设断点） ===")
    obs = session.reset()

    for step in range(1500):
        # <- 可在此设断点，查看每一步的数据
        action = session.get_action(obs)
        obs, rewards, done, info = session.step(action)

        # 提取数据
        package = session.get_package_state()
        slope = session.get_current_slope_angle()

        # 每 10 步打印一次
        if step % 10 == 0:
            print(
                f"Step {step:4d}: "
                f"package_x={package.x:7.2f}, "
                f"package_angle={package.angle:6.3f}, "
                f"slope={slope:5.2f}°, "
                f"reward={rewards[0]:.4f}"
            )

        if done:
            print(f"Episode 在第 {step} 步结束")
            break

    # ════════════════════════════════════════════════════════════════
    # 清理资源
    # ════════════════════════════════════════════════════════════════
    session.close()
    print(f"\n✓ 调试完成！TensorBoard 日志：{tensorboard_dir}")
    print(f"查看命令：tensorboard --logdir={tensorboard_dir}")


if __name__ == "__main__":
    main()
