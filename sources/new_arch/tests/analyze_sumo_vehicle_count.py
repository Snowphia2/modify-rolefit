#!/usr/bin/env python
"""
SUMO 默认车流量分析脚本

分析 grid4x4 网络在默认配置下的车辆数量分布，帮助判断 surge 事件注入的车辆数量是否合理。

运行方式：
    uv run python sources/new_arch/tests/analyze_sumo_vehicle_count.py
"""

import numpy as np
from common_logger import get_logger

logger = get_logger(__name__)


# ════════════════════════════════════════════════════════════════
# 分析配置
# ════════════════════════════════════════════════════════════════


NUM_ANALYSIS_STEPS = 200  # 分析的步数（足够多以观察稳定状态）
SURGE_MIN = 20  # surge 车辆数最小值（来自配置）
SURGE_MAX = 40  # surge 车辆数最大值（来自配置）


# ════════════════════════════════════════════════════════════════
# 核心分析函数
# ════════════════════════════════════════════════════════════════


def analyze_vehicle_count() -> None:
    """
    分析 SUMO 环境中默认的车辆数量分布

    统计指标：
    - 最小/最大/平均车辆数
    - 车辆数量随时间的变化
    - surge 车辆占比分析
    """
    # ════════════════════════════════════════════════════════════════
    # 1. 导入并创建环境
    # ════════════════════════════════════════════════════════════════
    from mmarl.framework.envs.sumo.mmarl.mmarl_sumo_env import MMARLSumoEnv
    from mmarl.framework.envs.sumo.mmarl.config import SumoEnvConfig

    print("\n" + "=" * 70)
    print("SUMO 默认车流量分析")
    print("=" * 70)

    # 创建配置（使用默认的 grid4x4 网络）
    cfg = SumoEnvConfig(
        num_seconds=3000,  # 足够长的仿真时间
        delta_time=5,  # 5 秒一步
        sumo_seed=42,  # 固定随机种子
        sumo_warnings=False,  # 关闭警告
    )

    print(f"\n[配置] 网络: {cfg.net_file}")
    print(f"[配置] 路由: {cfg.route_file}")
    print(f"[配置] delta_time: {cfg.delta_time}s")
    print(f"[配置] 分析步数: {NUM_ANALYSIS_STEPS}")

    # 创建环境
    env = MMARLSumoEnv(cfg)
    env.reset()

    # 获取 traci 对象
    sumo = env.root_env.sumo
    if sumo is None:
        print("\n[错误] env.root_env.sumo 为 None!")
        env.close()
        return

    print(f"\n[成功] 获取 traci 对象: {type(sumo)}")

    # ════════════════════════════════════════════════════════════════
    # 2. 运行仿真并记录车辆数量
    # ════════════════════════════════════════════════════════════════
    print(f"\n[开始分析] 运行 {NUM_ANALYSIS_STEPS} 步，记录车辆数量...")

    vehicle_counts = []  # 记录每一步的车辆数量

    for step in range(NUM_ANALYSIS_STEPS):
        # 随机动作（使用 get_single_action_space）
        actions = [
            np.array([env.get_single_action_space(agent).sample()])
            for agent in env.agents
        ]
        env.step(actions)

        # 获取当前车辆数量
        current_vehicles = sumo.vehicle.getIDList()
        count = len(current_vehicles)
        vehicle_counts.append(count)

        # 每 20 步输出一次进度
        if (step + 1) % 20 == 0:
            print(f"  Step {step + 1:3d}: 车辆数 = {count:3d}")

    # ════════════════════════════════════════════════════════════════
    # 3. 统计分析
    # ════════════════════════════════════════════════════════════════
    vehicle_counts_array = np.array(vehicle_counts)

    min_count = int(np.min(vehicle_counts_array))
    max_count = int(np.max(vehicle_counts_array))
    mean_count = float(np.mean(vehicle_counts_array))
    median_count = float(np.median(vehicle_counts_array))
    std_count = float(np.std(vehicle_counts_array))

    # 计算百分位数
    p25 = float(np.percentile(vehicle_counts_array, 25))
    p75 = float(np.percentile(vehicle_counts_array, 75))

    # ════════════════════════════════════════════════════════════════
    # 4. Surge 占比分析
    # ════════════════════════════════════════════════════════════════
    # 计算在不同基准车辆数下，surge 的占比
    surge_min_ratio_at_mean = (SURGE_MIN / mean_count * 100) if mean_count > 0 else 0
    surge_max_ratio_at_mean = (SURGE_MAX / mean_count * 100) if mean_count > 0 else 0

    surge_min_ratio_at_min = (SURGE_MIN / min_count * 100) if min_count > 0 else 0
    surge_max_ratio_at_max = (SURGE_MAX / max_count * 100) if max_count > 0 else 0

    # ════════════════════════════════════════════════════════════════
    # 5. 输出结果
    # ════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("统计结果")
    print("=" * 70)

    print("\n[车辆数量统计]")
    print(f"  最小: {min_count}")
    print(f"  最大: {max_count}")
    print(f"  平均: {mean_count:.2f}")
    print(f"  中位数: {median_count:.2f}")
    print(f"  标准差: {std_count:.2f}")
    print(f"  25% 分位数: {p25:.2f}")
    print(f"  75% 分位数: {p75:.2f}")

    print("\n[Surge 车辆占比分析]")
    print(f"  Surge 车辆数范围: {SURGE_MIN} - {SURGE_MAX}")
    print(f"\n  相对于平均车辆数 ({mean_count:.2f}):")
    print(f"    {SURGE_MIN} 辆 = {surge_min_ratio_at_mean:.1f}%")
    print(f"    {SURGE_MAX} 辆 = {surge_max_ratio_at_mean:.1f}%")
    print(f"\n  相对于最小车辆数 ({min_count}):")
    print(f"    {SURGE_MIN} 辆 = {surge_min_ratio_at_min:.1f}%")
    print(f"\n  相对于最大车辆数 ({max_count}):")
    print(f"    {SURGE_MAX} 辆 = {surge_max_ratio_at_max:.1f}%")

    # ════════════════════════════════════════════════════════════════
    # 6. 结论和建议
    # ════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("结论和建议")
    print("=" * 70)

    # 判断 surge 是否足够
    if mean_count > 0:
        avg_surge_ratio = (SURGE_MAX / mean_count * 100)
        if avg_surge_ratio < 20:
            print(f"\n⚠️  警告: Surge 车辆占比偏低 ({avg_surge_ratio:.1f}%)")
            print("   建议: 考虑增加 surge 车辆数量，使其达到平均车辆数的 20-30%")
        elif avg_surge_ratio > 50:
            print(f"\n⚠️  警告: Surge 车辆占比偏高 ({avg_surge_ratio:.1f}%)")
            print("   建议: 考虑减少 surge 车辆数量，避免过度拥堵")
        else:
            print(f"\n✅ Surge 车辆占比合理 ({avg_surge_ratio:.1f}%)")
            print(f"   当前配置 ({SURGE_MIN}-{SURGE_MAX} 辆) 应该能产生明显的交通影响")

    # 输出车辆数量变化趋势
    print("\n[车辆数量变化趋势]")
    print(f"  前 10 步平均: {np.mean(vehicle_counts[:10]):.2f}")
    print(f"  中间 10 步平均: {np.mean(vehicle_counts[NUM_ANALYSIS_STEPS//2-5:NUM_ANALYSIS_STEPS//2+5]):.2f}")
    print(f"  后 10 步平均: {np.mean(vehicle_counts[-10:]):.2f}")

    # ════════════════════════════════════════════════════════════════
    # 7. 清理
    # ════════════════════════════════════════════════════════════════
    env.close()

    print("\n" + "=" * 70)
    print("分析完成")
    print("=" * 70)


# ════════════════════════════════════════════════════════════════
# 入口
# ════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    analyze_vehicle_count()
