#!/usr/bin/env python
"""
TrafficSurgeEvent 功能验证测试

验证 TrafficSurgeEvent 是否真正通过 traci 添加车辆到 SUMO 仿真中。

运行方式：
    uv run python sources/new_arch/tests/test_traffic_surge_event.py
"""

import os
import numpy as np
from common_logger import get_logger

logger = get_logger(__name__)


# ════════════════════════════════════════════════════════════════
# 测试配置
# ════════════════════════════════════════════════════════════════


# ════════════════════════════════════════════════════════════════
# 可选环境变量覆盖（便于快速复现）
#
# - SURGE_NUM_VEHICLES: 注入车辆数（默认 30）
# - SURGE_ROUTE_ID: 指定单一路由 ID（默认 None，表示随机路由）
# - SURGE_DEPART_SPEED: departSpeed（默认 "max"）
# - SURGE_DEPART_LANE: departLane（默认 "best"）
# - SUMO_NET_FILE: net_file 覆盖
# - SUMO_ROUTE_FILE: route_file 覆盖
# ════════════════════════════════════════════════════════════════

NUM_WARMUP_STEPS = 10  # 预热步数
NUM_VEHICLES_TO_ADD = int(os.getenv("SURGE_NUM_VEHICLES", "30"))
NUM_POST_SURGE_STEPS = 5  # 触发后观察步数
SURGE_ROUTE_ID = os.getenv("SURGE_ROUTE_ID", "").strip() or None
SURGE_DEPART_SPEED = os.getenv("SURGE_DEPART_SPEED", "max")
SURGE_DEPART_LANE = os.getenv("SURGE_DEPART_LANE", "best")
SUMO_NET_FILE = os.getenv("SUMO_NET_FILE", "").strip() or None
SUMO_ROUTE_FILE = os.getenv("SUMO_ROUTE_FILE", "").strip() or None


# ════════════════════════════════════════════════════════════════
# 核心测试函数
# ════════════════════════════════════════════════════════════════


def test_traffic_surge_event() -> bool:
    """
    测试 TrafficSurgeEvent 功能

    :return: 测试是否通过
    """
    # ════════════════════════════════════════════════════════════════
    # 1. 导入并创建环境
    # ════════════════════════════════════════════════════════════════
    from mmarl.framework.envs.sumo.mmarl.mmarl_sumo_env import MMARLSumoEnv
    from mmarl.framework.envs.sumo.mmarl.config import SumoEnvConfig
    from mmarl.framework.envs.sumo.mmarl.events.traffic_surge_event import (
        TrafficSurgeEvent,
    )
    from mmarl.framework.envs.sumo.mmarl.events.params import TrafficSurgeParams

    print("\n" + "=" * 60)
    print("TrafficSurgeEvent 功能验证测试")
    print("=" * 60)

    # 创建配置（默认使用 grid4x4，可通过环境变量覆盖）
    cfg = SumoEnvConfig(
        num_seconds=3000,  # 足够长的仿真时间
        delta_time=5,  # 5 秒一步
        sumo_seed=42,  # 固定随机种子
        sumo_warnings=False,  # 关闭警告
    )
    if SUMO_NET_FILE is not None:
        cfg.net_file = SUMO_NET_FILE
    if SUMO_ROUTE_FILE is not None:
        cfg.route_file = SUMO_ROUTE_FILE

    print(f"\n[配置] 网络: {cfg.net_file}")
    print(f"[配置] 路由: {cfg.route_file}")
    print(f"[配置] delta_time: {cfg.delta_time}s")
    if SURGE_ROUTE_ID is not None:
        print(f"[配置] 强制路由: {SURGE_ROUTE_ID}")
    print(f"[配置] 注入车辆数: {NUM_VEHICLES_TO_ADD}")
    print(f"[配置] depart_speed: {SURGE_DEPART_SPEED}")
    print(f"[配置] depart_lane: {SURGE_DEPART_LANE}")

    # 创建环境
    env = MMARLSumoEnv(cfg)
    env.reset()

    # 获取 traci 对象
    sumo = env.root_env.sumo
    if sumo is None:
        print("\n[错误] env.root_env.sumo 为 None!")
        env.close()
        return False

    print(f"\n[成功] 获取 traci 对象: {type(sumo)}")

    # ════════════════════════════════════════════════════════════════
    # 2. 检查可用路由
    # ════════════════════════════════════════════════════════════════
    available_routes = sumo.route.getIDList()
    print(f"\n[路由] 可用路由数量: {len(available_routes)}")
    if available_routes:
        print(f"[路由] 前 5 个路由: {available_routes[:5]}")

    if not available_routes:
        print("\n[警告] 没有可用路由！TrafficSurgeEvent 无法添加车辆")
        env.close()
        return False

    # ════════════════════════════════════════════════════════════════
    # 3. 预热：运行若干 step
    # ════════════════════════════════════════════════════════════════
    print(f"\n[预热] 运行 {NUM_WARMUP_STEPS} 步...")

    for step in range(NUM_WARMUP_STEPS):
        # 随机动作（使用 get_single_action_space）
        actions = [
            np.array([env.get_single_action_space(agent).sample()])
            for agent in env.agents
        ]
        env.step(actions)

    # 记录预热后的车辆数量
    vehicles_before = sumo.vehicle.getIDList()
    count_before = len(vehicles_before)
    print(f"\n[预热完成] 当前车辆数量: {count_before}")
    print(f"[车辆列表] 前 10 个: {vehicles_before[:10]}")

    # ════════════════════════════════════════════════════════════════
    # 4. 触发 TrafficSurgeEvent
    # ════════════════════════════════════════════════════════════════
    print(f"\n[触发] 创建 TrafficSurgeEvent (添加 {NUM_VEHICLES_TO_ADD} 辆车)...")

    event = TrafficSurgeEvent(
        params=TrafficSurgeParams(
            trigger_step=NUM_WARMUP_STEPS,  # 当前步数
            num_vehicles=NUM_VEHICLES_TO_ADD,
            route_ids=[SURGE_ROUTE_ID] if SURGE_ROUTE_ID is not None else None,
            depart_speed=SURGE_DEPART_SPEED,
            depart_lane=SURGE_DEPART_LANE,
        )
    )

    # 手动触发 after_step（模拟 hook 调用）
    ctx = {"step": NUM_WARMUP_STEPS}
    event.after_step(env, {}, ctx)

    # 立即检查车辆数量
    # 注意：SUMO 的 vehicle.add() 是"预定"行为，车辆在下一个 simulationStep() 后才真正进入
    vehicles_after_immediate = sumo.vehicle.getIDList()
    count_after_immediate = len(vehicles_after_immediate)
    print(f"\n[触发后立即] 车辆数量: {count_after_immediate}")
    print("[说明] vehicle.add() 是预定行为，需等待下一个 step 车辆才会出现")

    # 查找 surge_ 前缀的车辆（此时应该还没有）
    surge_vehicles_immediate = [v for v in vehicles_after_immediate if v.startswith("surge_")]
    print(f"[surge 车辆] 数量: {len(surge_vehicles_immediate)}")

    # ════════════════════════════════════════════════════════════════
    # 5. 运行更多 step，观察车辆变化
    # ════════════════════════════════════════════════════════════════
    print(f"\n[观察] 运行 {NUM_POST_SURGE_STEPS} 步，观察车辆变化...")

    for step in range(NUM_POST_SURGE_STEPS):
        # 随机动作（使用 get_single_action_space）
        actions = [
            np.array([env.get_single_action_space(agent).sample()])
            for agent in env.agents
        ]
        env.step(actions)

        # 获取当前车辆信息
        current_vehicles = sumo.vehicle.getIDList()
        surge_count = len([v for v in current_vehicles if v.startswith("surge_")])

        print(
            f"  Step {NUM_WARMUP_STEPS + 1 + step}: "
            f"总车辆 {len(current_vehicles)}, surge 车辆 {surge_count}"
        )

    # ════════════════════════════════════════════════════════════════
    # 6. 验证 surge 车辆详细信息
    # ════════════════════════════════════════════════════════════════
    final_vehicles = sumo.vehicle.getIDList()
    final_surge = [v for v in final_vehicles if v.startswith("surge_")]

    if final_surge:
        print("\n[surge 车辆详情] 检查前 3 辆:")
        for veh_id in final_surge[:3]:
            try:
                speed = sumo.vehicle.getSpeed(veh_id)
                position = sumo.vehicle.getPosition(veh_id)
                lane_id = sumo.vehicle.getLaneID(veh_id)
                print(f"  {veh_id}: 速度={speed:.2f}m/s, 位置={position}, 车道={lane_id}")
            except Exception as e:
                print(f"  {veh_id}: 获取信息失败 - {e}")

    # ════════════════════════════════════════════════════════════════
    # 7. 清理并输出结论
    # ════════════════════════════════════════════════════════════════
    env.close()

    print("\n" + "=" * 60)
    print("测试结果")
    print("=" * 60)
    print(f"  预热后车辆数: {count_before}")
    print(f"  触发后立即检查: {count_after_immediate} (预期不变)")
    print(f"  最终车辆数: {len(final_vehicles)}")
    print(f"  最终 surge 车辆数: {len(final_surge)}")

    # 判定测试结果：使用最终的 surge 车辆数量
    success = len(final_surge) > 0
    if success:
        print(f"\n✅ 测试通过: TrafficSurgeEvent 成功添加 {len(final_surge)} 辆车!")
        print("   车辆在 vehicle.add() 后的下一个 step 正确进入仿真")
    else:
        print("\n❌ 测试失败: 未检测到 surge 车辆")

    return success


# ════════════════════════════════════════════════════════════════
# 入口
# ════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    import sys

    success = test_traffic_surge_event()
    sys.exit(0 if success else 1)
