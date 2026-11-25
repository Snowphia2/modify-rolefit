"""
================================================================
MAPDN LLM Role Inspect —— MAPDN 调用现场快照（JSON 含 sgen 电压）
================================================================
每次 LLM 角色调用时，落盘一份 JSON：

    {out_dir}/ep{N}_step{S:05d}.json
        - step / roles / reasoning
        - voltages: 每个 sgen 当前的 vm_pu（标幺值）+ 在合规区间外标记
        - prompt / response_raw

mapdn 没有可视化能力（pandapower 网络图在 headless 必崩），
所以这里**不输出 PNG**，只输出文本式 JSON。

启用：export LLM_ROLE_INSPECT_DIR=/tmp/mapdn_inspect
不设环境变量则完全不落盘，零开销。

设计要点：
- 电压数据从 real_env.powergrid 直接读：
    bus 电压：res_bus["vm_pu"]
    sgen→bus 映射：sgen["bus"]
- 合规区间标 in_range bool，让 JSON 一眼能扫"哪些越限"
================================================================
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

VOLTAGE_LOWER = 0.95
VOLTAGE_UPPER = 1.05


def dump_inspection(
    out_dir: str,
    episode_idx: int,
    step: int,
    real_env: Any,
    agent_ids: list[str],
    prompt: str,
    response_raw: str,
    roles: dict[str, str],
    reasoning: dict[str, str] | None = None,
) -> None:
    """落盘 JSON（含 sgen 电压）。

    Args:
        out_dir: 输出目录
        episode_idx: episode 序号
        step: 当前 cur_step
        real_env: VoltageControl 实例（含 .powergrid.sgen / .powergrid.res_bus）
        agent_ids: agent_id 列表，顺序对应 sgen 索引
        prompt / response_raw: LLM 通信原文
        roles / reasoning: 解析后的判定结果
    """
    os.makedirs(out_dir, exist_ok=True)
    stem = f"ep{episode_idx}_step{step:05d}"
    json_path = os.path.join(out_dir, f"{stem}.json")

    voltages = _extract_voltages(real_env, agent_ids)

    payload = {
        "episode": episode_idx,
        "step": step,
        "roles": roles,
        "reasoning": reasoning or {},
        "voltages": voltages,
        "prompt": prompt,
        "response_raw": response_raw,
    }
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception as e:
        _warn(f"写 JSON 失败: {type(e).__name__}: {e}")


def _extract_voltages(real_env: Any, agent_ids: list[str]) -> dict[str, dict]:
    """从 pandapower 电网状态抽取每个 sgen 的当前电压。

    返回：{agent_id: {"bus": int, "vm_pu": float, "in_range": bool, "deviation": float}}
        deviation: 偏离合规区间中心 1.0 的程度（带符号；越大越严重）
    """
    result: dict[str, dict] = {}
    try:
        sgen = real_env.powergrid.sgen
        res_bus = real_env.powergrid.res_bus
    except AttributeError as e:
        _warn(f"无法访问 powergrid.sgen / res_bus: {e}")
        return {aid: {"bus": -1, "vm_pu": float("nan"), "in_range": False, "deviation": 0.0}
                for aid in agent_ids}

    for idx, aid in enumerate(agent_ids):
        try:
            bus_id = int(sgen.iloc[idx]["bus"])
            vm_pu = float(res_bus.loc[bus_id, "vm_pu"])
        except Exception as e:
            _warn(f"读 sgen {idx} 电压失败: {e}")
            bus_id, vm_pu = -1, float("nan")

        in_range = VOLTAGE_LOWER <= vm_pu <= VOLTAGE_UPPER
        result[aid] = {
            "bus": bus_id,
            "vm_pu": round(vm_pu, 4),
            "in_range": in_range,
            "deviation": round(vm_pu - 1.0, 4),
        }
    return result


def _warn(msg: str) -> None:
    print(f"[mapdn_llm_role_inspect][WARN] {msg}", file=sys.stderr)
