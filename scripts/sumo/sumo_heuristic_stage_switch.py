"""SUMO 三策略切换的无 LLM 规则基线。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from scripts.sumo.sumo_stage_switch_common import get_sumo_root_env


@dataclass(frozen=True)
class HeuristicStageDecision:
    """一次按实时入向队列作出的阶段选择。"""

    target_stage: str
    emergency_nodes: tuple[str, ...]
    max_lane_queue: float
def select_heuristic_stage(
    env: Any,
    obses: list[Any],
    *,
    emergency_queue_threshold: float,
) -> HeuristicStageDecision:
    """按与 LLM 完全相同的观测向量中的入向队列选择策略。

    LLM manager 优先从 observation 切片 ``lane_queue``，而不是再次调用
    TraCI。规则基线复用这一切片，以免二者读取时刻或包装层不同而得到不同
    的交通状态。
    """

    root_env = get_sumo_root_env(env)
    ts_ids = list(getattr(root_env, "ts_ids", []))
    if len(obses) != len(ts_ids):
        raise ValueError(f"观测数与信号节点数不一致: {len(obses)} != {len(ts_ids)}")

    emergency_nodes: list[str] = []
    max_lane_queue = 0.0
    for ts_id, obs in zip(ts_ids, obses, strict=True):
        traffic_signal = root_env.traffic_signals[ts_id]
        lane_count = len(traffic_signal.lanes)
        dynamic_start = traffic_signal.num_green_phases + 1
        queue_start = dynamic_start + lane_count
        queue_end = queue_start + lane_count
        lane_queues = [float(value) for value in obs[queue_start:queue_end]]
        if len(lane_queues) != lane_count:
            raise ValueError(f"节点 {ts_id} 的队列观测长度异常")
        node_max_queue = max(lane_queues, default=0.0)
        max_lane_queue = max(max_lane_queue, node_max_queue)
        if node_max_queue >= emergency_queue_threshold:
            emergency_nodes.append(str(ts_id))

    if len(emergency_nodes) >= 2:
        target_stage = "stabilization"
    elif emergency_nodes:
        target_stage = "redistribution"
    else:
        target_stage = "balanced"
    return HeuristicStageDecision(
        target_stage=target_stage,
        emergency_nodes=tuple(emergency_nodes),
        max_lane_queue=max_lane_queue,

    )


def should_fire_heuristic(args: Any, step_idx: int) -> bool:
    """以与 LLM 相同的默认调度频率检查规则，保证横向比较公平。"""

    frequency = int(args.heuristic_frequency)
    offset = int(args.heuristic_step_offset)
    if frequency <= 0:
        raise ValueError("heuristic_frequency 必须为正整数")
    periodic_start = frequency + offset
    return step_idx >= periodic_start and (step_idx - offset) % frequency == 0
